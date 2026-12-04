"""
src/spark_scoring.py
====================
Detector scoring inside Spark executors (CPU), used by scripts/scoring/score_hn_spark.py.

The model is loaded ONCE per Python worker process and kept in this module's cache: this module
lives in src/ (importable on every executor through PYTHONPATH=/workspace), so the cache survives
between tasks when Spark reuses Python workers (the default). Defining the cache in the
spark-submit script itself would reload the model for every task.
"""

from __future__ import annotations

import numpy as np

_CACHE: dict = {}


def get_scorer(detector: str, model_path: str, max_length: int, threads: int = 1):
    """Return fn(list_of_texts, batch_size) -> np.ndarray of scores (higher = more AI)."""
    key = (detector, model_path, max_length)
    if key in _CACHE:
        return _CACHE[key]

    import torch
    torch.set_num_threads(max(1, threads))   # one Spark task per core: keep torch from oversubscribing

    if detector == "roberta":
        from src.inference import load_detector, score_texts
        tok, model, device = load_detector(model_path)

        def fn(texts, batch_size):
            return score_texts(texts, tok, model, device, batch_size=batch_size, max_length=max_length)
    elif detector == "perplexity":
        from src.zero_shot import PerplexityDetector
        det = PerplexityDetector(model_path, max_length=max_length)

        def fn(texts, batch_size):
            return det.score(texts, batch_size=batch_size)
    else:
        raise ValueError(f"unknown detector: {detector}")

    _CACHE[key] = fn
    return fn


def score_series(texts, detector: str, model_path: str, max_length: int, threads: int, batch_size: int) -> np.ndarray:
    fn = get_scorer(detector, model_path, max_length, threads)
    clean = ["" if t is None or (isinstance(t, float) and t != t) else str(t) for t in texts]
    return np.asarray(fn(clean, batch_size), dtype=np.float32)
