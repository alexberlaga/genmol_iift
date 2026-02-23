from __future__ import annotations

import numpy as np
import torch


def resample_batch(alphas: torch.Tensor, resampling_rate: float = 0.4) -> torch.Tensor:
    """
    Stochastic keep-mask based on a learned log_c threshold via bisection.

    Args:
        alphas: (B,) tensor of log weights (or any scalar scores).
        resampling_rate: target *discard* fraction in [0, 1].
                         NOTE: this function returns a KEEP mask.

    Returns:
        keep_mask: (B,) bool tensor; True means keep the sample.
    """
    if alphas.ndim != 1:
        raise ValueError(f"alphas must be 1D (B,), got shape={tuple(alphas.shape)}")

    # Clamp resampling_rate to sane range
    resampling_rate = float(resampling_rate)
    if resampling_rate < 0.0 or resampling_rate > 1.0:
        raise ValueError("resampling_rate must be in [0, 1]")

    compute_resampling_ratio = lambda lq, log_c: 1.0 - torch.clip(torch.exp(lq - log_c), 0.0, 1.0)

    # initial guess
    log_c = torch.median(alphas)
    resampling_ratio = compute_resampling_ratio(alphas, log_c)

    # bisection search for choosing c so that mean(resampling_ratio) ~= resampling_rate
    c_low = log_c
    c_high = log_c

    ratio_high = torch.mean(resampling_ratio)
    ratio_low = ratio_high.clone()

    it = 0
    # Expand upper bound until ratio_high >= target
    while ratio_high < resampling_rate:
        c_low = c_high
        ratio_low = ratio_high
        c_high = c_high + np.log(2.0) * it
        resampling_ratio = compute_resampling_ratio(alphas, c_high)
        ratio_high = torch.mean(resampling_ratio)
        it += 1
        if it > 10000:
            raise ValueError("Maximum number of iterations reached while increasing c_high.")

    # Expand lower bound until ratio_low <= target
    while ratio_low > resampling_rate:
        c_high = c_low
        ratio_high = ratio_low
        c_low = c_high - np.log(2.0) * it
        resampling_ratio = compute_resampling_ratio(alphas, c_low)
        ratio_low = torch.mean(resampling_ratio)
        it += 1
        if it > 10000:
            raise ValueError("Maximum number of iterations reached while decreasing c_low.")

    # Final bisection
    c_mid = c_high
    while (ratio_high - ratio_low) > 1e-4:
        c_mid = 0.5 * (c_low + c_high)
        resampling_ratio = compute_resampling_ratio(alphas, c_mid)
        ratio_mid = torch.mean(resampling_ratio)
        if ratio_mid < resampling_rate:
            c_low = c_mid
            ratio_low = ratio_mid
        else:
            c_high = c_mid
            ratio_high = ratio_mid

    log_c = c_mid
    resampling_ratio = compute_resampling_ratio(alphas, log_c)

    # sample discard mask: True means discard
    discard = torch.rand_like(resampling_ratio) <= resampling_ratio
    keep = ~discard
    return keep


def compute_ess(log_weights: torch.Tensor) -> float:
    """
    Compute ESS ratio in (0, 1] from log importance weights.

    Args:
        log_weights: (B,)

    Returns:
        ess_ratio: float = ESS / B
    """
    if log_weights.ndim != 1:
        raise ValueError(f"log_weights must be 1D (B,), got shape={tuple(log_weights.shape)}")

    # normalize for stability
    lw = log_weights - torch.max(log_weights)
    w = torch.exp(lw)
    w = w / w.sum()

    ess = 1.0 / (w.pow(2).sum())
    ess_ratio = ess / float(w.numel())
    return float(ess_ratio.item())


def adaptive_resampling_rate(
    log_weights: torch.Tensor,
    ess_threshold: float = 0.5,
    min_rate: float = 0.5,
    max_rate: float = 0.95,
) -> tuple[float, float]:
    """
    Returns keep_rate (fraction kept) and ess_ratio.
    """
    ess_ratio = compute_ess(log_weights)

    if ess_ratio >= ess_threshold:
        rate = max_rate
    else:
        # linear interpolation
        rate = min_rate + (max_rate - min_rate) * (ess_ratio / ess_threshold)

    # clamp
    rate = float(max(min_rate, min(max_rate, rate)))
    return rate, ess_ratio


def resample_batch_adaptive(
    log_weights: torch.Tensor,
    ess_threshold: float = 0.5,
    min_keep_rate: float = 0.5,
    max_keep_rate: float = 0.95,
) -> tuple[torch.Tensor, float, float]:
    """
    Adaptive keep-mask using ESS -> keep_rate -> discard_rate -> resample_batch.

    Args:
        log_weights: (B,)
        ess_threshold: ESS ratio threshold
        min_keep_rate: minimum fraction to KEEP
        max_keep_rate: maximum fraction to KEEP

    Returns:
        keep_mask: (B,) bool tensor (True means keep)
        keep_rate: float used
        ess_ratio: float computed
    """
    if log_weights.ndim != 1:
        raise ValueError(f"log_weights must be 1D (B,), got shape={tuple(log_weights.shape)}")

    keep_rate, ess_ratio = adaptive_resampling_rate(
        log_weights,
        ess_threshold=ess_threshold,
        min_rate=min_keep_rate,
        max_rate=max_keep_rate,
    )

    # resample_batch expects fraction to DISCARD
    discard_rate = 1.0 - keep_rate
    keep_mask = resample_batch(log_weights, resampling_rate=discard_rate)

    return keep_mask, keep_rate, ess_ratio
