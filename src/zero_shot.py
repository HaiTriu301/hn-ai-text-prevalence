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
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_lm(name: str, device: torch.device):
    if device.type == "cuda":   # bf16 on RTX 30xx and newer, fp16 on older GPUs
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    return model


def _load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def _batches(texts, batch_size):
    """Length-sorted batches (less padding); yields (indices, texts). Shows a progress bar."""
    texts = ["" if t is None else str(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    n_batches = (len(texts) + batch_size - 1) // batch_size
    for start in tqdm(range(0, len(texts), batch_size), total=n_batches, unit="batch", mininterval=5):
        idx = order[start:start + batch_size]
        yield idx, [texts[i] for i in idx]


def _token_ce(logits, input_ids, mask):
    """Mean next-token cross-entropy per sequence (= log perplexity)."""
    shift_logits = logits[:, :-1].float()
    shift_ids = input_ids[:, 1:]
    shift_mask = mask[:, 1:].float()
    # flatten to (tokens, vocab): ~40x faster on GPU than cross_entropy on a transposed (B, V, T) view
    vocab = shift_logits.size(-1)
    ce = F.cross_entropy(shift_logits.reshape(-1, vocab), shift_ids.reshape(-1),
                         reduction="none").view(shift_ids.shape)
    return (ce * shift_mask).sum(1) / shift_mask.sum(1).clamp(min=1)


def _split_on_oom(fn, chunk, tag: str) -> np.ndarray:
    """Run fn(chunk); on GPU out-of-memory, split the batch in two and retry (down to 1 text)."""
    try:
        return fn(chunk)
    except torch.OutOfMemoryError:
        if len(chunk) == 1:
            raise
        torch.cuda.empty_cache()
        half = len(chunk) // 2
        print(f"[{tag}] GPU out of memory with batch {len(chunk)} -> retrying as {half} + {len(chunk) - half}")
        return np.concatenate([_split_on_oom(fn, chunk[:half], tag), _split_on_oom(fn, chunk[half:], tag)])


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
    def _log_ppl_chunk(self, chunk) -> np.ndarray:
        enc = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits          # model dtype; float32 copy made one sequence at a time
        return np.array([_token_ce(logits[i:i + 1], enc["input_ids"][i:i + 1],
                                   enc["attention_mask"][i:i + 1]).item()
                         for i in range(len(chunk))], dtype=np.float32)

    def score(self, texts, batch_size: int = 16) -> np.ndarray:
        """Oriented score: HIGHER = MORE LIKELY AI (= -log perplexity)."""
        out = np.empty(len(texts), dtype=np.float32)
        for idx, chunk in _batches(texts, batch_size):
            out[idx] = -_split_on_oom(self._log_ppl_chunk, chunk, "perplexity")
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
    def _ratio_chunk(self, chunk) -> np.ndarray:
        enc = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt").to(self.device)
        # logits stay in the model dtype (bf16/fp16); the vocab-sized float32 math below is done
        # one sequence at a time, so peak GPU memory barely grows with the batch size
        # (vocab = 151,936 for Qwen: one float32 copy of a 4 x 256 batch is already ~620 MB)
        obs_logits = self.observer(**enc).logits
        perf_logits = self.performer(**enc).logits
        ids = enc["input_ids"][:, 1:]
        m = enc["attention_mask"][:, 1:].float()

        ratios = np.empty(len(chunk), dtype=np.float32)
        for i in range(len(chunk)):
            log_q_perf = torch.log_softmax(perf_logits[i, :-1].float(), dim=-1)   # (T-1, V)
            p_obs = torch.softmax(obs_logits[i, :-1].float(), dim=-1)
            ce = -log_q_perf.gather(-1, ids[i].unsqueeze(-1)).squeeze(-1)      # performer log PPL per token
            x_ent = -(p_obs * log_q_perf).sum(-1)                              # cross-perplexity per token
            n = m[i].sum().clamp(min=1)
            log_ppl = (ce * m[i]).sum() / n
            x_ppl = (x_ent * m[i]).sum() / n
            ratios[i] = (log_ppl / x_ppl).item()
            del log_q_perf, p_obs, ce, x_ent
        return ratios

    def raw_scores(self, texts, batch_size: int = 8) -> np.ndarray:
        """Binoculars ratio as in the paper (LOW = AI)."""
        out = np.empty(len(texts), dtype=np.float32)
        for idx, chunk in _batches(texts, batch_size):
            out[idx] = _split_on_oom(self._ratio_chunk, chunk, "binoculars")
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
