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
    """Probability of the AI class (label 1) for each text.
    Texts are processed in length-sorted batches (less padding = faster), then put back in order.
    """
    texts = ["" if t is None else str(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    scores = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        logits = model(**enc).logits
        scores[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return scores
