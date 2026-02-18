# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""IIFT reward-alignment script for GenMol guidance-head fine-tuning.

This script:
1) Loads a pretrained GenMol checkpoint.
2) Freezes the backbone and trains guidance head parameters only.
3) Samples proposal trajectories while retaining per-step log-prob terms.
4) Evaluates rewards with a pluggable reward callable.
5) Optimizes a clipped/stabilized importance-weighted IIFT objective.
6) Saves aligned checkpoints under ``checkpoints_iift/``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
from tdc import Oracle

from genmol.model import GenMol
from genmol.sampler import ROOT_DIR, Sampler
from genmol.utils.bracket_safe_converter import BracketSAFEConverter

import safe as sf


RewardFn = Callable[[Sequence[str]], Sequence[float]]


@dataclass
class IIFTConfig:
    checkpoint_path: str
    reward_name: str = 'qed'
    reward_callable: str | None = None
    reward_scale: float = 1.0
    reward_clip: float = 10.0
    reward_baseline_momentum: float = 0.95

    batch_size: int = 32
    max_steps: int = 2_000
    save_every: int = 200
    eval_every: int = 50

    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0

    softmax_temp: float = 1.2
    randomness: float = 2.0
    min_add_len: int = 24
    prompt_mode: str = 'fragment_completion'  # denovo|fragment_completion|fragment_linking_onestep
    fragment_csv: str = 'data/fragments.csv'
    fragment_col: str = 'motif_extension'

    importance_clip: float = 10.0
    importance_weight_clip: float = 20.0
    entropy_coef: float = 1e-3
    eps: float = 1e-8

    seed: int = 42
    device: str = 'cuda'
    output_dir: str = 'checkpoints_iift'


class RewardBaseline:
    def __init__(self, momentum: float) -> None:
        self.momentum = momentum
        self.value: float | None = None

    def center(self, rewards: torch.Tensor) -> torch.Tensor:
        current_mean = float(rewards.mean().item())
        if self.value is None:
            self.value = current_mean
        else:
            self.value = self.momentum * self.value + (1 - self.momentum) * current_mean
        return rewards - self.value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_reward_fn(cfg: IIFTConfig) -> RewardFn:
    if cfg.reward_callable:
        module_name, fn_name = cfg.reward_callable.split(':', 1)
        module = importlib.import_module(module_name)
        reward_fn = getattr(module, fn_name)
        return reward_fn

    oracle = Oracle(cfg.reward_name)

    def reward_fn(smiles_batch: Sequence[str]) -> Sequence[float]:
        valid_smiles = [s if s else '' for s in smiles_batch]
        return oracle(valid_smiles)

    return reward_fn


def choose_device(device: str) -> torch.device:
    if device.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(device)


def _build_fragment_prompt_inputs(sampler: Sampler, cfg: IIFTConfig) -> torch.Tensor:
    if cfg.prompt_mode == 'denovo':
        x = torch.hstack([
            torch.full((1, 1), sampler.model.bos_index),
            torch.full((1, 1), sampler.model.eos_index),
        ])
        return sampler._insert_mask(x, cfg.batch_size, min_add_len=cfg.min_add_len)

    df = pd.read_csv(Path(ROOT_DIR) / cfg.fragment_csv)
    if cfg.fragment_col not in df.columns:
        raise KeyError(f'Column "{cfg.fragment_col}" not found in {cfg.fragment_csv}.')

    fragments = df[cfg.fragment_col].dropna().tolist()
    chosen = random.choices(fragments, k=cfg.batch_size)
    use_bracket_safe = sampler.model.config.training.get('use_bracket_safe')

    prompts = []
    for frag in chosen:
        if cfg.prompt_mode == 'fragment_linking_onestep':
            if use_bracket_safe:
                encoded_frag = BracketSAFEConverter(slicer=None).encoder(frag, allow_empty=True)
            else:
                encoded_frag = sf.SAFEConverter(slicer=None).encoder(frag, allow_empty=True)
            encoded = encoded_frag + '.'
        elif cfg.prompt_mode == 'fragment_completion':
            encoded = sf.SAFEConverter(ignore_stereo=True).encoder(frag, allow_empty=True) + '.'
        else:
            raise ValueError(f'Unsupported prompt_mode: {cfg.prompt_mode}')

        x = sampler.model.tokenizer(
            [encoded],
            return_tensors='pt',
            truncation=True,
            max_length=sampler.model.config.model.max_position_embeddings,
        )['input_ids']
        prompts.append(sampler._insert_mask(x, 1, min_add_len=cfg.min_add_len)[0])

    max_len = max(t.size(0) for t in prompts)
    pad = sampler.model.tokenizer.pad_token_id
    padded = [torch.hstack([t, torch.full((max_len - t.size(0),), pad, dtype=t.dtype)]) for t in prompts]
    return torch.stack(padded)


def _decode_samples(sampler: Sampler, x: torch.Tensor) -> list[str | None]:
    return sampler._decode_samples(x, fix=True)


def sample_guided_trajectories(
    model: GenMol,
    sampler: Sampler,
    x_init: torch.Tensor,
    softmax_temp: float,
    randomness: float,
) -> tuple[list[str | None], torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Sample trajectories and return decoded samples and importance statistics.

    Returns:
        samples, summed_log_ratio, per_step_log_ratio, entropy_terms
    """
    x = x_init.to(model.device)
    pad_index = model.tokenizer.pad_token_id
    attention_mask = x != pad_index

    num_steps = max(model.mdlm.get_num_steps_confidence(x), 2)
    log_ratio_sum = torch.zeros(x.shape[0], device=x.device)
    entropy_terms = torch.zeros(x.shape[0], device=x.device)
    per_step: list[torch.Tensor] = []

    for i in range(num_steps):
        t_step = 1.0 - (i / max(num_steps - 1, 1))
        t = torch.full((x.shape[0],), t_step, device=x.device, dtype=torch.float32)
        mask_positions = x == model.mask_index

        with torch.no_grad():
            outputs = model.backbone(
                x,
                attention_mask,
                output_hidden_states=model.use_guidance and model.guidance_input_type == 'hidden_states',
            )
            base_logits = outputs['logits']
            hidden_states = outputs.hidden_states[-1] if outputs.hidden_states is not None else None

        logits = model._apply_guidance(base_logits, hidden_states, t, mask_positions=mask_positions)

        x_prev = x.clone()
        x = model.mdlm.step_confidence(logits, x, i, num_steps, softmax_temp, randomness)
        sampled_idx = (x_prev == model.mask_index) & (x != x_prev)

        step_ratio = torch.zeros(x.shape[0], device=x.device)
        if sampled_idx.any():
            sampled_rows, sampled_cols = sampled_idx.nonzero(as_tuple=True)
            sampled_tokens = x[sampled_rows, sampled_cols]

            guided_log_probs = torch.log_softmax(logits / softmax_temp, dim=-1)
            base_log_probs = torch.log_softmax(base_logits / softmax_temp, dim=-1)

            guided_token_logps = guided_log_probs[sampled_rows, sampled_cols, sampled_tokens]
            base_token_logps = base_log_probs[sampled_rows, sampled_cols, sampled_tokens]
            step_ratio.index_add_(0, sampled_rows, guided_token_logps - base_token_logps)

            token_entropy = -(guided_log_probs[sampled_rows, sampled_cols].exp() * guided_log_probs[sampled_rows, sampled_cols]).sum(dim=-1)
            entropy_terms.index_add_(0, sampled_rows, token_entropy)

        log_ratio_sum = log_ratio_sum + step_ratio
        per_step.append(step_ratio)

    decoded = _decode_samples(sampler, x)
    return decoded, log_ratio_sum, per_step, entropy_terms / max(num_steps, 1)


def compute_iift_loss(
    rewards: torch.Tensor,
    log_ratio: torch.Tensor,
    entropy: torch.Tensor,
    baseline: RewardBaseline,
    cfg: IIFTConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = rewards * cfg.reward_scale
    rewards = torch.clamp(rewards, -cfg.reward_clip, cfg.reward_clip)
    centered = baseline.center(rewards)

    clipped_log_ratio = torch.clamp(log_ratio, -cfg.importance_clip, cfg.importance_clip)
    importance = torch.exp(clipped_log_ratio)
    importance = torch.clamp(importance, 0.0, cfg.importance_weight_clip)

    weighted = centered * importance
    policy_objective = weighted.mean()
    entropy_bonus = entropy.mean()
    loss = -(policy_objective + cfg.entropy_coef * entropy_bonus)

    stats = {
        'reward_mean': float(rewards.mean().item()),
        'reward_centered_mean': float(centered.mean().item()),
        'importance_mean': float(importance.mean().item()),
        'importance_max': float(importance.max().item()),
        'log_ratio_mean': float(log_ratio.mean().item()),
        'entropy_mean': float(entropy_bonus.item()),
        'loss': float(loss.item()),
    }
    return loss, stats


def save_aligned_checkpoint(model: GenMol, optimizer: torch.optim.Optimizer, step: int, cfg: IIFTConfig) -> str:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f'iift_step_{step:06d}.pt'
    torch.save(
        {
            'step': step,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'config': vars(cfg),
        },
        ckpt_path,
    )
    return str(ckpt_path)


def align_iift(cfg: IIFTConfig) -> None:
    set_seed(cfg.seed)
    device = choose_device(cfg.device)

    model = GenMol.load_from_checkpoint(cfg.checkpoint_path)
    model.freeze_backbone = True
    model.use_guidance = True
    if model.guidance_head is None:
        raise RuntimeError('Checkpoint does not have guidance_head enabled; cannot run IIFT alignment.')

    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.parameters():
        if p is not None:
            p.requires_grad = False
    for p in model.guidance_head.parameters():
        p.requires_grad = True

    model = model.to(device)
    model.train()
    model.backbone.eval()

    sampler = Sampler(cfg.checkpoint_path)
    sampler.model = model
    sampler.mdlm = model.mdlm
    sampler.mdlm.to_device(model.device)

    reward_fn = load_reward_fn(cfg)
    reward_baseline = RewardBaseline(momentum=cfg.reward_baseline_momentum)

    optimizer = torch.optim.AdamW(
        model.guidance_head.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    for step in range(1, cfg.max_steps + 1):
        prompts = _build_fragment_prompt_inputs(sampler, cfg).to(model.device)
        decoded, log_ratio, step_terms, entropy = sample_guided_trajectories(
            model=model,
            sampler=sampler,
            x_init=prompts,
            softmax_temp=cfg.softmax_temp,
            randomness=cfg.randomness,
        )

        reward_inputs = [s if s is not None else '' for s in decoded]
        reward_vals = torch.tensor(reward_fn(reward_inputs), dtype=torch.float32, device=model.device)

        loss, stats = compute_iift_loss(reward_vals, log_ratio, entropy, reward_baseline, cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.guidance_head.parameters(), cfg.grad_clip_norm)
        optimizer.step()

        if step % cfg.eval_every == 0 or step == 1:
            step_stack = torch.stack(step_terms)
            print(
                f"[step {step:05d}] loss={stats['loss']:.4f} "
                f"reward={stats['reward_mean']:.4f} "
                f"imp={stats['importance_mean']:.4f} "
                f"logr={stats['log_ratio_mean']:.4f} "
                f"step_term_std={step_stack.std().item():.4f}"
            )

        if step % cfg.save_every == 0 or step == cfg.max_steps:
            path = save_aligned_checkpoint(model, optimizer, step, cfg)
            print(f'Saved aligned checkpoint: {path}')


def parse_args() -> IIFTConfig:
    parser = argparse.ArgumentParser(description='Run IIFT alignment updates for GenMol guidance head.')
    parser.add_argument('--checkpoint_path', required=True)
    parser.add_argument('--config_json', default=None, help='Optional path to JSON file overriding defaults.')

    args = parser.parse_args()
    cfg = IIFTConfig(checkpoint_path=args.checkpoint_path)

    if args.config_json:
        overrides = json.loads(Path(args.config_json).read_text())
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise KeyError(f'Unknown config override key: {key}')
            setattr(cfg, key, value)

    return cfg


if __name__ == '__main__':
    align_iift(parse_args())
