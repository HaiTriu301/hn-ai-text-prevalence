"""
src/metrics.py
==============
Metric functions for a binary detector.

Conventions:
  y_true : 0 = human-written, 1 = AI-generated
  scores : detector output, higher = more AI-like (RoBERTa: log-odds; zero-shot: their own scale)
  probs  : optional probability of AI in [0, 1], only for the fixed 0.5 threshold
  A text is FLAGGED as AI when score > threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def threshold_at_fpr(y_true, scores, target_fpr: float) -> float:
    """Smallest threshold whose false-positive rate on human texts is <= target_fpr.
    Flagging rule: score > threshold.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    neg = np.sort(scores[y_true == 0])
    if len(neg) == 0:
        raise ValueError("No human texts (label 0): cannot set a threshold by FPR.")
    # allow at most floor(target_fpr * n) human texts above the threshold
    k = int(np.floor(target_fpr * len(neg)))
    return float(neg[len(neg) - 1 - k]) if k < len(neg) else float(neg[0]) - 1e-12


def rates_at_threshold(y_true, scores, threshold: float) -> dict:
    """Confusion-matrix based metrics at a given threshold."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    pred = (scores > threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * precision * tpr / (precision + tpr) if precision + tpr and not np.isnan(precision) else float("nan")
    return {
        "threshold": float(threshold),
        "tpr": tpr, "fpr": fpr, "precision": precision, "f1": f1,
        "accuracy": (tp + tn) / len(y_true) if len(y_true) else float("nan"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def summarize(y_true, scores, target_fpr: float = 0.01, probs=None) -> dict:
    """Overall metrics: AUROC, average precision, metrics at probability 0.5 and at the FPR-calibrated threshold.
    The 0.5 metrics use `probs` when given (RoBERTa); otherwise they are applied to `scores` as is."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    out = {"n": int(len(y_true)), "n_human": int((y_true == 0).sum()), "n_ai": int((y_true == 1).sum())}
    both = out["n_human"] > 0 and out["n_ai"] > 0
    out["auroc"] = float(roc_auc_score(y_true, scores)) if both else float("nan")
    out["average_precision"] = float(average_precision_score(y_true, scores)) if both else float("nan")
    out["at_0.5"] = rates_at_threshold(y_true, np.asarray(probs, dtype=float) if probs is not None else scores, 0.5)
    if out["n_human"] > 0:
        thr = threshold_at_fpr(y_true, scores, target_fpr)
        out[f"at_fpr_{target_fpr:g}"] = rates_at_threshold(y_true, scores, thr)
    return out


def breakdown(df: pd.DataFrame, group_col: str, threshold: float) -> pd.DataFrame:
    """Per-group metrics at a fixed threshold.
    - flag_rate = share of texts flagged as AI in the group.
      For a human-only group this is the group's FPR; for an AI-only group it is the TPR.
    - tpr / fpr = flag rate among the group's AI / human texts (NaN if the group has none).
    - auroc is computed only when the group contains both classes.
    """
    rows = []
    for g, part in df.groupby(group_col, dropna=False):
        y, s = part["label"].to_numpy(), part["score"].to_numpy()
        flagged = s > threshold
        both = (y == 0).any() and (y == 1).any()
        rows.append({
            group_col: g,
            "n": len(part),
            "n_human": int((y == 0).sum()),
            "n_ai": int((y == 1).sum()),
            "flag_rate": float(flagged.mean()),
            "tpr": float(flagged[y == 1].mean()) if (y == 1).any() else np.nan,
            "fpr": float(flagged[y == 0].mean()) if (y == 0).any() else np.nan,
            "auroc": float(roc_auc_score(y, s)) if both else np.nan,
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def roc_points(y_true, scores):
    """(fpr, tpr) arrays for plotting a ROC curve."""
    fpr, tpr, _ = roc_curve(np.asarray(y_true), np.asarray(scores, dtype=float))
    return fpr, tpr
