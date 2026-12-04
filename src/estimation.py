"""
src/estimation.py
=================
Prevalence estimation: from per-text flags to "% of AI texts" with a confidence interval.

  classify_and_count : share of texts flagged (biased: includes false alarms, misses some AI)
  adjusted_count     : corrects that share with the detector's TPR and FPR measured on the
                       Hacker News test set:   p = (q - FPR) / (TPR - FPR), clipped to [0, 1]
  bootstrap_ci       : 95% interval by resampling texts (and optionally the calibration set)
"""

from __future__ import annotations

import numpy as np


def classify_and_count(flags) -> float:
    flags = np.asarray(flags, dtype=float)
    return float(flags.mean()) if len(flags) else float("nan")


def adjusted_count(q: float, tpr: float, fpr: float) -> float:
    """Adjusted Classify & Count (Forman, 2008)."""
    if tpr - fpr <= 0:
        return float("nan")
    return float(np.clip((q - fpr) / (tpr - fpr), 0.0, 1.0))


def bootstrap_ci(flags, tpr: float, fpr: float, rounds: int = 1000, alpha: float = 0.05,
                 calib_human_flags=None, calib_ai_flags=None, seed: int = 42) -> tuple:
    """95% CI of the adjusted prevalence.

    If calib_human_flags / calib_ai_flags are given, TPR and FPR are re-estimated in every
    round as well, so their uncertainty is included in the interval.
    Returns (estimate, low, high).
    """
    rng = np.random.default_rng(seed)
    flags = np.asarray(flags, dtype=float)
    estimate = adjusted_count(flags.mean(), tpr, fpr)
    values = []
    for _ in range(rounds):
        q = rng.choice(flags, size=len(flags), replace=True).mean()
        t, f = tpr, fpr
        if calib_ai_flags is not None and calib_human_flags is not None:
            t = rng.choice(np.asarray(calib_ai_flags, float), size=len(calib_ai_flags), replace=True).mean()
            f = rng.choice(np.asarray(calib_human_flags, float), size=len(calib_human_flags), replace=True).mean()
        values.append(adjusted_count(q, t, f))
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2]) if len(values) else (np.nan, np.nan)
    return float(estimate), float(low), float(high)


# ---------------------------------------------------------------- vectorised helpers (phase 7 bootstrap)

def adjusted_count_array(q, tpr, fpr) -> np.ndarray:
    """adjusted_count for arrays (broadcasting). NaN where TPR - FPR <= 0."""
    q, tpr, fpr = (np.asarray(x, dtype=float) for x in (q, tpr, fpr))
    denom = tpr - fpr
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(denom > 0, (q - fpr) / denom, np.nan)
    return np.clip(p, 0.0, 1.0)


def bootstrap_means(values, rounds: int, rng, weights=None, max_cells: int = 20_000_000) -> np.ndarray:
    """`rounds` bootstrap replicates of the (weighted) mean of `values` (resampling rows with replacement).
    Works in chunks so large groups do not need rounds x n memory at once."""
    v = np.asarray(values, dtype=float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    n = len(v)
    if n == 0:
        return np.full(rounds, np.nan)
    out = np.empty(rounds)
    step = max(1, max_cells // n)
    for start in range(0, rounds, step):
        k = min(step, rounds - start)
        idx = rng.integers(0, n, size=(k, n))
        ww = w[idx]
        out[start:start + k] = (ww * v[idx]).sum(axis=1) / ww.sum(axis=1)
    return out
