import numpy as np
import torch
from tqdm import tqdm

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

    if dataset_tensors.shape[0] < buffer_size:
        return torch.cat([dataset_tensors, x_new], dim=0)

    # FIFO drop oldest K
    k = x_new.shape[0]
    if k >= buffer_size:
        return x_new[-buffer_size:]
    return torch.cat([dataset_tensors[k:], x_new], dim=0)


def _compute_rewards_aligned(samples, is_valid, reward_fn, device="cpu"):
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
    # reward_fn should return list/np array of floats
    r = reward_fn(valid_samples)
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


# ---------------------------------------------------------------------
# Outer + inner loop (IIFT)
# ---------------------------------------------------------------------
dataset_tensors = None  # replay buffer of token ids, shape (N, L)

for outer_iter in tqdm(range(args.num_steps), desc="Outer iterations"):
    # ------------------------------------------------------------
    # OUTER: propose samples from current guided sampler
    # ------------------------------------------------------------
    # Put control in train mode (even though sampling uses no_grad)
    # If you attached control as model.guidance_head:
    if model.guidance_head is not None:
        model.guidance_head.train()
    # If you attached control to sampler.control:
    if getattr(sampler, "control", None) is not None:
        sampler.control.train()

    # Create masked starting sequences (de novo style)
    x_prompt = torch.hstack([
        torch.full((1, 1), model.bos_index),
        torch.full((1, 1), model.eos_index),
    ])
    x_prompt = sampler._insert_mask(x_prompt, num_samples=args.batch_size, min_add_len=args.min_add_len).to(args.device)

    with torch.no_grad():
        samples, info = sampler.generate(
            x_prompt,
            softmax_temp=args.softmax_temp,
            randomness=args.randomness,
            gamma=getattr(args, "gamma", 0.0),
            w=getattr(args, "w", 0.0),
            return_details=True,
        )

    # Aligned stats
    is_valid = info["is_valid"].to("cpu").bool()                     # (B,)
    log_rnd = info["log_rnd_discrete"].to("cpu").float()             # (B,)
    x_final = info.get("x_final", None)                              # (B, L) on cpu if you added it
    if x_final is None:
        raise ValueError("generate(return_details=True) must return x_final for token-buffer training.")

    # Compute rewards outside (aligned)
    rewards = _compute_rewards_aligned(samples, is_valid, reward_fn, device="cpu")  # (B,)

    # Importance weights (aligned)
    if args.only_reward:
        log_iw = rewards / args.temperature
    else:
        log_iw = rewards / args.temperature + log_rnd

    # Mask invalid / -inf rewards out of resampling pool
    valid_pool = torch.isfinite(log_iw) & is_valid
    pool_idx = torch.where(valid_pool)[0]
    if pool_idx.numel() == 0:
        print("[outer] all samples invalid; skipping")
        continue

    # ------------------------------------------------------------
    # Resampling (IIFT) — no MH accept/reject here
    # ------------------------------------------------------------
    resampling_local, keep_rate, ess_ratio = resample_batch_adaptive(
        log_iw[pool_idx].squeeze(),
        ess_threshold=args.ess_threshold,
        min_keep_rate=args.min_keep_rate,
        max_keep_rate=args.max_keep_rate,
    )
    resampled_idx = pool_idx[resampling_local]  # indices into original batch

    x_resampled = x_final[resampled_idx].to(torch.long)  # (K, L) token ids
    log_iw_resampled = log_iw[resampled_idx]

    mean_reward = rewards[pool_idx].mean().item()
    print(f"[outer {outer_iter}] ESS ratio={ess_ratio:.3f} keep_rate={keep_rate:.3f} "
          f"valid={pool_idx.numel()}/{len(samples)} mean_reward={mean_reward:.4f}")
    print(f"[outer {outer_iter}] log_iw: mean={log_iw_resampled.mean().item():.3f} "
          f"std={log_iw_resampled.std().item():.3f} min={log_iw_resampled.min().item():.3f} "
          f"max={log_iw_resampled.max().item():.3f}")

    # ------------------------------------------------------------
    # Update replay buffer
    # ------------------------------------------------------------
    dataset_tensors = _append_to_buffer(dataset_tensors, x_resampled, buffer_size=args.buffer_size)
    print(f"[outer {outer_iter}] replay buffer size: {dataset_tensors.shape[0]}")

    # ------------------------------------------------------------
    # INNER: train control on replay buffer with MDLM loss
    # ------------------------------------------------------------
    inner_losses = []
    # small loader over token ids
    tmp_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(dataset_tensors),
        batch_size=args.inner_batch_size,
        shuffle=True,
        drop_last=False,
    )
    tmp_iter = iter(tmp_loader)

    for _ in tqdm(range(args.inner_iter), desc="Inner iterations", leave=False):
        try:
            x_train = next(tmp_iter)[0]
        except StopIteration:
            tmp_iter = iter(tmp_loader)
            x_train = next(tmp_iter)[0]

        optimizer.zero_grad()

        # Control loss (backbone no-grad, control grad)
        loss = finetuning_genmol_control_loss(x_train, model=model, device=args.device)
        loss.backward()

        if args.clip_gradient:
            # Clip whichever control you’re optimizing
            if model.guidance_head is not None:
                torch.nn.utils.clip_grad_norm_(model.guidance_head.parameters(), args.clip_value)
            if getattr(sampler, "control", None) is not None:
                torch.nn.utils.clip_grad_norm_(sampler.control.parameters(), args.clip_value)

        optimizer.step()
        inner_losses.append(loss.item())

    scheduler.step()

    # ------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------
    if not args.no_wandb:
        wandb.log({
            "outer_iter": outer_iter,
            "mean_reward_valid": mean_reward,
            "ess_ratio": float(ess_ratio),
            "keep_rate": float(keep_rate),
            "samples_after_resampling": int(x_resampled.shape[0]),
            "buffer_size": int(dataset_tensors.shape[0]),
            "inner_loss_mean": float(np.mean(inner_losses)),
            "inner_loss_std": float(np.std(inner_losses)),
            "log_iw_mean": float(log_iw_resampled.mean().item()),
            "log_iw_std": float(log_iw_resampled.std().item()),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })



