"""
src/inference.py
================
Load a fine-tuned detector and score texts. Shared by training and prediction scripts.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_detector(model_dir: str):
    """Return (tokenizer, model, device) with the model in eval mode."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return tokenizer, model, device


@torch.no_grad()
def score_texts(texts, tokenizer, model, device, batch_size: int = 64, max_length: int = 256) -> np.ndarray:
    """Log-odds of the AI class for each text: logit(ai) - logit(human). Higher = more AI.
    Why not the softmax probability: in float32 it rounds to exactly 1.0 once the model is very
    confident (logit gap > ~17), so many human and AI texts tie at 1.0 and the FPR = 1 % threshold
    breaks. Log-odds keep the same order without saturating; probability = sigmoid(log-odds),
    see to_prob(). Texts are processed in length-sorted batches, then put back in order.
    """
    texts = ["" if t is None else str(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    scores = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        logits = model(**enc).logits
        logits = logits.float()
        scores[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return scores


def to_prob(log_odds) -> np.ndarray:
    """Probability of AI from log-odds (float64 sigmoid, for display / the 0.5 default threshold)."""
    z = np.asarray(log_odds, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))
