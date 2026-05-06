import numpy as np
import torch
from tqdm import tqdm
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from genmol.utils.hf_setup import configure_hf_offline_mode
configure_hf_offline_mode(["datamol-io/safe-gpt"])
import hydra
import omegaconf
from tqdm import tqdm

from genmol.sampler import Sampler
from genmol.utils.utils_data import get_last_checkpoint
from genmol.iift.resampling import resample_batch_adaptive
from genmol.iift.rewards import reward_fn, get_oracle
from hydra.utils import get_original_cwd

import logging
for name in [
    "lightning.pytorch",
    "pytorch_lightning",
    "lightning",
]:
    logging.getLogger(name).setLevel(logging.ERROR)


# omegaconf.OmegaConf.register_new_resolver("cwd", os.getcwd)
# omegaconf.OmegaConf.register_new_resolver("device_count", torch.cuda.device_count)
# omegaconf.OmegaConf.register_new_resolver("eval", eval)
# omegaconf.OmegaConf.register_new_resolver("div_up", lambda x, y: (x + y - 1) // y)
# ---------------------------------------------------------------------
# Helpers: replay buffer update (stores token ids) + safe reward eval
# ---------------------------------------------------------------------
def _append_to_buffer(dataset_tensors, x_new, buffer_size: int):
    """
    dataset_tensors: (N, L) token ids or None
    x_new: (K, L) token ids
    """
    
    if dataset_tensors is None:
        dataset_tensors = x_new
        return dataset_tensors
        
    print('x new size', x_new.shape[0], 'buffer_size', dataset_tensors.shape[0], 'max_buffer_size', buffer_size)
    if dataset_tensors.shape[0] < buffer_size:
        return torch.cat([dataset_tensors, x_new], dim=0)

    # FIFO drop oldest K
    k = x_new.shape[0]
    
    if k >= buffer_size:
        return x_new[-buffer_size:]
    return torch.cat([dataset_tensors[k:], x_new], dim=0)


def _compute_rewards_aligned(samples, is_valid, reward_name, oracle, device="cpu"):
    """
    samples: list length B (may include None)
    is_valid: torch.BoolTensor length B
    returns rewards: torch.FloatTensor length B (invalid -> -inf)
    """
    B = len(samples)
    rewards = torch.full((B,), float("-inf"), device=device)

    valid_idx = torch.where(is_valid)[0].tolist()
    if not valid_idx:
        return rewards

    valid_samples = [samples[i] for i in valid_idx]
    r = reward_fn(valid_samples, reward_name=reward_name, oracle=oracle)
    r = torch.tensor(r, dtype=torch.float32, device=device)
    rewards[valid_idx] = r
    return rewards



# ---------------------------------------------------------------------
# Inner-loop loss: MDLM loss with backbone frozen, control trainable
# ---------------------------------------------------------------------
def finetuning_genmol_control_loss(input_ids, model, device):
    """
    input_ids: (B, L) token ids (ground truth sequences from buffer)
    model: GenMol instance (sampler.model)
    Returns scalar loss.
    """
    input_ids = input_ids.to(device)
    attention_mask = (input_ids != model.tokenizer.pad_token_id).to(dtype=torch.long)

    # sample time and corrupt
    t = model.mdlm.sample_time(input_ids.shape[0]).to(device)
    xt = model.mdlm.forward_process(input_ids, t)

    mask_positions = (xt == model.mask_index)

    # Backbone forward with NO grad to save memory
    # We still need hidden states if guidance_input_type == 'hidden_states'
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.float32):
            outputs = model.backbone(
                xt,
                attention_mask,
                output_hidden_states=model.use_guidance and getattr(model, "guidance_input_type", "hidden_states") == "hidden_states",
            )
        base_logits = outputs["logits"].detach()
        hidden_states = outputs.hidden_states[-1].detach() if outputs.hidden_states is not None else None

    # Apply control/guidance head with grad
    logits = model._apply_guidance(base_logits, hidden_states, t, mask_positions=mask_positions)

    # Standard MDLM loss
    # Use same reduction as training_step (mean over batch)
    loss = model.mdlm.loss(logits, input_ids, xt, t, mask=attention_mask).mean()
    return loss


@hydra.main(version_base=None, config_path="../configs", config_name="base")
def train_iift(config):
    import json
    from collections import defaultdict
    
    iift = config.iift
    metrics = []
    log_every = int(iift.get("log_every", 1))
    save_every = int(iift.get("save_every", 1))
    
    out_dir = iift.get("out_dir", "iift_runs")
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    
    # ---- 0) get iift config block ----
    if not config.get("iift"):
        raise ValueError("Config must include an `iift:` block (num_steps, inner_iter, etc.)")

    
    device = torch.device(iift.get("device", "cuda"))

    reward_name = str(iift.get("oracle", "nitrogen_carbon_ratio"))
    print('reward name:', reward_name)
    oracle = get_oracle(reward_name) 
   

    # ---- 1) checkpoint ----
    ckpt_path = iift.get("ckpt_path", None)
    if ckpt_path is None:
        ckpt_path = get_last_checkpoint(os.path.join(get_original_cwd(), 'checkpoints'))
    if ckpt_path is None:
        raise ValueError("No checkpoint found. Set iift.ckpt_path or train a base model first.")

    # ---- 2) load sampler/model ----
    sampler = Sampler(ckpt_path)
    model = sampler.model
    model.to(device)
    # ---- 2.5) optionally load control head ----
    control_state = iift.get("control_state", None)
    if control_state is not None:
        print(f"Loading control head from: {control_state}")
        control_model = torch.load(control_state, map_location=device)
        model.guidance_head.load_state_dict(control_model, strict=True)

    # ---- 3) freeze backbone, train control ----
    for p in model.backbone.parameters():
        p.requires_grad = False
    model.backbone.eval()

    if model.guidance_head is None:
        raise ValueError("No guidance_head found. Enable guidance.enabled: true in config.")
    model.guidance_head.train()

    optimizer = torch.optim.AdamW(model.guidance_head.parameters(), lr=float(iift.lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(iift.num_steps), eta_min=float(iift.lr) / 100.0
    )

    # ---- 4) replay buffer ----
    dataset_tensors = None  # stores token ids (N, L)
    

    # ---- 5) outer loop ----
    for outer_iter in tqdm(range(int(iift.num_steps)), desc="Outer iterations"):
        optimizer.zero_grad(set_to_none=True)

        # (A) build masked prompt
        x_prompt = torch.hstack([
            torch.full((1, 1), model.bos_index),
            torch.full((1, 1), model.eos_index),
        ])
        x_prompt = sampler._insert_mask(
            x_prompt,
            num_samples=int(iift.batch_size),
            min_add_len=int(iift.get("min_add_len", 40)),
        ).to(device)

        # (B) propose
        with torch.no_grad():
            samples, info = sampler.generate(
                x_prompt,
                softmax_temp=float(iift.get("softmax_temp", 1.2)),
                randomness=float(iift.get("randomness", 2.0)),
                gamma=float(iift.get("gamma", 0.0)),
                w=float(iift.get("w", 0.0)),
                return_details=True,
            )

        is_valid = info["is_valid"].bool()
        log_rnd = info["log_rnd_discrete"].to(device=device, dtype=torch.float32)
        x_final = info.get("x_final", None).to(device)
        if x_final is None:
            raise ValueError("generate(return_details=True) must include x_final for replay-buffer training.")

        # (C) reward
        rewards = _compute_rewards_aligned(samples, is_valid, reward_name, oracle, device=device)
        # print(rewards)

        # (D) importance weights
        if bool(iift.get("only_reward", False)):
            log_iw = rewards / float(iift.temperature)
        else:
            log_iw = rewards / float(iift.temperature) + log_rnd


        # valid pool for resampling
        valid_pool = torch.isfinite(log_iw) & is_valid.to(device)
        pool_idx = torch.where(valid_pool)[0]
        if pool_idx.numel() == 0:
            print(f"[outer {outer_iter}] all invalid; skip")
            continue
        
        
        keep_mask_local, keep_rate, ess_ratio = resample_batch_adaptive(
            log_iw[pool_idx].squeeze(),
            ess_threshold=float(iift.get("ess_threshold", 0.5)),
            min_keep_rate=float(iift.get("min_keep_rate", 0.5)),
            max_keep_rate=float(iift.get("max_keep_rate", 0.95)),
        )

        kept_idx = pool_idx[keep_mask_local]
        x_resampled = x_final[kept_idx]
        log_iw_resampled = log_iw[kept_idx]

        pool_rewards = rewards[pool_idx].detach()
        kept_rewards = rewards[kept_idx].detach()
        
        def _stat_line(x):
            x = x.float()
            finite = torch.isfinite(x)
            if not finite.any():
                return "all non-finite"
            xf = x[finite]
            return f"mean={xf.mean():.4f} std={xf.std():.4f} min={xf.min():.4f} max={xf.max():.4f}"
        
        print(f"reward_pool: {_stat_line(pool_rewards)}")
        print(f"reward_kept: {_stat_line(kept_rewards)}")

        # (F) update buffer
        dataset_tensors = _append_to_buffer(dataset_tensors, x_resampled.cpu(), buffer_size=int(iift.buffer_size))

        # ---- 6) inner loop ----
        inner_losses = []
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(dataset_tensors),
            batch_size=int(iift.get("inner_batch_size", 128)),
            shuffle=True,
            drop_last=False,
        )
        it = iter(loader)

        for _ in tqdm(range(int(iift.inner_iter)), desc="Inner iterations", leave=False):
            try:
                x_train = next(it)[0]
            except StopIteration:
                it = iter(loader)
                x_train = next(it)[0]

            optimizer.zero_grad(set_to_none=True)

            loss = finetuning_genmol_control_loss(x_train, model=model, device=device)
            loss.backward()

            if bool(iift.get("clip_gradient", True)):
                torch.nn.utils.clip_grad_norm_(model.guidance_head.parameters(), float(iift.get("clip_value", 0.1)))

            optimizer.step()
            inner_losses.append(loss.item())

        def _tensor_stats(x):
            x = x.float()
            finite = torch.isfinite(x)
            if not finite.any():
                return dict(mean=None, std=None, min=None, max=None)
            xf = x[finite]
            return dict(
                mean=float(xf.mean()),
                std=float(xf.std()),
                min=float(xf.min()),
                max=float(xf.max()),
            )
        
        outer_stats = {
            "outer_iter": outer_iter,
            "buffer_size": int(dataset_tensors.shape[0]) if dataset_tensors is not None else 0,
            "keep_rate": float(keep_rate),
            "ess_ratio": float(ess_ratio),
            "reward_pool": _tensor_stats(pool_rewards),
            "reward_kept": _tensor_stats(kept_rewards),
            "log_iw_pool": _tensor_stats(log_iw[pool_idx].detach()),
            "inner_loss_mean": float(np.mean(inner_losses)) if inner_losses else None,
            "inner_loss_std": float(np.std(inner_losses)) if inner_losses else None,
            "lr": float(scheduler.get_last_lr()[0]),
        }

        metrics.append(outer_stats)
        
        # write immediately (safer for cluster crashes)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(outer_stats) + "\n")

        if (outer_iter + 1) % save_every == 0:
            control_path = os.path.join(out_dir, f"control_epoch_{outer_iter+1}.pt")
            torch.save(model.guidance_head.state_dict(), control_path)
            
        topk = min(10, len(samples))
        idx = torch.topk(torch.nan_to_num(rewards, nan=-1e9), k=topk).indices.tolist()
        print("top rewards:", [(float(rewards[i].cpu()), samples[i]) for i in idx])
        scheduler.step()

        print(f"[outer {outer_iter}] buffer={dataset_tensors.shape[0]} "
              f"inner_loss_mean={np.mean(inner_losses):.4f} keep_rate={keep_rate:.3f} ess={ess_ratio:.3f}")

   
    torch.save(model.guidance_head.state_dict(), os.path.join(out_dir, "control.pt"))


if __name__ == "__main__":
    train_iift()