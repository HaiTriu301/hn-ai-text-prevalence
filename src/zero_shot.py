"""
src/zero_shot.py
================
Zero-shot detectors (no training): perplexity baseline and Binoculars.

Both return scores oriented like the RoBERTa probability: HIGHER = MORE LIKELY AI,
so src/metrics.py, calibration and estimation work the same for every detector.

  perplexity  score = -log PPL(text)                    (AI text tends to have low perplexity)
  binoculars  score = -(log PPL_performer / X-PPL)      (Hans et al., ICML 2024; low ratio = AI)

Binoculars, following the reference implementation (github.com/ahans30/Binoculars):
  log PPL = mean over tokens of cross-entropy of the text under the PERFORMER model
  X-PPL   = mean over tokens of  sum_v  p_observer(v) * (-log p_performer(v))
The two models must share one tokenizer (e.g. a base model and its instruct version).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_lm(name: str, device: torch.device):
    if device.type == "cuda":   # bf16 on RTX 30xx and newer, fp16 on older GPUs
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    return model


def _load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def _batches(texts, batch_size):
    """Length-sorted batches (less padding); yields (indices, texts)."""
    texts = ["" if t is None else str(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        yield idx, [texts[i] for i in idx]


def _token_ce(logits, input_ids, mask):
    """Mean next-token cross-entropy per sequence (= log perplexity)."""
    shift_logits = logits[:, :-1].float()
    shift_ids = input_ids[:, 1:]
    shift_mask = mask[:, 1:].float()
    ce = F.cross_entropy(shift_logits.transpose(1, 2), shift_ids, reduction="none")
    return (ce * shift_mask).sum(1) / shift_mask.sum(1).clamp(min=1)


# -----------------------------------------------------------------------------
# Perplexity baseline
# -----------------------------------------------------------------------------
class PerplexityDetector:
    def __init__(self, model_name: str, device=None, max_length: int = 256):
        self.device = device or get_device()
        self.tokenizer = _load_tokenizer(model_name)
        self.model = _load_lm(model_name, self.device)
        self.max_length = max_length

    @torch.no_grad()
    def score(self, texts, batch_size: int = 16) -> np.ndarray:
        out = np.empty(len(texts), dtype=np.float32)
        for idx, chunk in _batches(texts, batch_size):
            enc = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            log_ppl = _token_ce(logits, enc["input_ids"], enc["attention_mask"])
            out[idx] = (-log_ppl).cpu().numpy()
        return out


# -----------------------------------------------------------------------------
# Binoculars
# -----------------------------------------------------------------------------
class BinocularsDetector:
    def __init__(self, observer_name: str, performer_name: str, device=None, max_length: int = 256):
        self.device = device or get_device()
        self.tokenizer = _load_tokenizer(observer_name)
        check = _load_tokenizer(performer_name)
        if self.tokenizer.get_vocab() != check.get_vocab():
            raise ValueError("Binoculars needs two models with the same tokenizer.")
        self.observer = _load_lm(observer_name, self.device)
        self.performer = _load_lm(performer_name, self.device)
        self.max_length = max_length

    @torch.no_grad()
    def raw_scores(self, texts, batch_size: int = 8) -> np.ndarray:
        """Binoculars ratio as in the paper (LOW = AI)."""
        out = np.empty(len(texts), dtype=np.float32)
        for idx, chunk in _batches(texts, batch_size):
            enc = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            obs_logits = self.observer(**enc).logits[:, :-1].float()
            perf_logits = self.performer(**enc).logits.float()
            mask = enc["attention_mask"]

            log_ppl = _token_ce(perf_logits, enc["input_ids"], mask)
            p_obs = torch.softmax(obs_logits, dim=-1)
            log_q_perf = torch.log_softmax(perf_logits[:, :-1], dim=-1)
            x_ent = -(p_obs * log_q_perf).sum(-1)                     # per position
            m = mask[:, 1:].float()
            x_ppl = (x_ent * m).sum(1) / m.sum(1).clamp(min=1)

            out[idx] = (log_ppl / x_ppl).cpu().numpy()
        return out

    def score(self, texts, batch_size: int = 8) -> np.ndarray:
        """Oriented score: HIGHER = MORE LIKELY AI."""
        return -self.raw_scores(texts, batch_size)


def build_detector(name: str, max_length: int, device=None, perplexity_model: str = None,
                   observer: str = None, performer: str = None):
    """Factory used by scripts: name in {'perplexity', 'binoculars'}."""
    if name == "perplexity":
        return PerplexityDetector(perplexity_model, device, max_length)
    if name == "binoculars":
        return BinocularsDetector(observer, performer, device, max_length)
    raise ValueError(f"unknown zero-shot detector: {name}")
