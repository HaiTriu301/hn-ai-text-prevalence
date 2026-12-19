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

GPU memory
----------
The heavy part is not the models but the logits: batch x tokens x vocabulary
(Qwen2.5 vocabulary = 151,936 -> 8 texts x 256 tokens = 311M numbers per model).
To keep memory low:
  * logits stay in half precision; the float32 maths is done ONE TEXT AT A TIME
  * batches are processed LONGEST FIRST, so an out-of-memory error shows up at the start, not after an hour
  * on CUDA out-of-memory the batch is split in half and retried automatically (down to 1 text)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from tqdm.auto import tqdm
except ImportError:                       # progress bar is optional
    def tqdm(it, **_):
        return it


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


def _seq_token_ce(logits_1, ids_1, n_tokens: int) -> torch.Tensor:
    """log perplexity of ONE text: mean next-token cross-entropy over its real tokens (float32)."""
    if n_tokens < 2:
        return torch.tensor(float("nan"))
    return F.cross_entropy(logits_1[: n_tokens - 1].float(), ids_1[1:n_tokens], reduction="mean")


def _seq_cross_entropy(obs_1, perf_1, n_tokens: int) -> torch.Tensor:
    """X-PPL of ONE text: mean over positions of sum_v p_obs(v) * -log p_perf(v) (float32)."""
    if n_tokens < 2:
        return torch.tensor(float("nan"))
    p_obs = torch.softmax(obs_1[: n_tokens - 1].float(), dim=-1)
    log_q = torch.log_softmax(perf_1[: n_tokens - 1].float(), dim=-1)
    return -(p_obs * log_q).sum(-1).mean()


class _ZeroShotBase:
    """Shared batching with longest-first order and automatic split on CUDA out-of-memory."""

    def _score_batch(self, texts):            # implemented by subclasses, returns np.ndarray
        raise NotImplementedError

    def _encode(self, texts):
        return self.tokenizer(texts, truncation=True, max_length=self.max_length,
                              padding=True, return_tensors="pt").to(self.device)

    def _score_with_backoff(self, texts):
        try:
            return self._score_batch(texts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(texts) == 1:
                raise RuntimeError(
                    "CUDA out of memory even for ONE text. Lower --max_length (e.g. 128) or use a "
                    "smaller model pair (e.g. Qwen/Qwen2.5-0.5B + Qwen/Qwen2.5-0.5B-Instruct).") from None
            half = len(texts) // 2
            return np.concatenate([self._score_with_backoff(texts[:half]),
                                   self._score_with_backoff(texts[half:])])

    @torch.inference_mode()
    def _run(self, texts, batch_size: int) -> np.ndarray:
        texts = ["" if t is None else str(t) for t in texts]
        order = np.argsort([-len(t) for t in texts])          # longest first
        out = np.empty(len(texts), dtype=np.float32)
        starts = range(0, len(texts), batch_size)
        for start in tqdm(starts, total=len(starts), desc=type(self).__name__, unit="batch"):
            idx = order[start:start + batch_size]
            out[idx] = self._score_with_backoff([texts[i] for i in idx])
        return out


# -----------------------------------------------------------------------------
# Perplexity baseline
# -----------------------------------------------------------------------------
class PerplexityDetector(_ZeroShotBase):
    def __init__(self, model_name: str, device=None, max_length: int = 256):
        self.device = device or get_device()
        self.tokenizer = _load_tokenizer(model_name)
        self.model = _load_lm(model_name, self.device)
        self.max_length = max_length

    def _score_batch(self, texts):
        enc = self._encode(texts)
        logits = self.model(**enc).logits                     # half precision on GPU
        lengths = enc["attention_mask"].sum(1).tolist()
        vals = [-_seq_token_ce(logits[i], enc["input_ids"][i], n).item() for i, n in enumerate(lengths)]
        del logits
        return np.array(vals, dtype=np.float32)

    def score(self, texts, batch_size: int = 16) -> np.ndarray:
        return self._run(texts, batch_size)


# -----------------------------------------------------------------------------
# Binoculars
# -----------------------------------------------------------------------------
class BinocularsDetector(_ZeroShotBase):
    def __init__(self, observer_name: str, performer_name: str, device=None, max_length: int = 256):
        self.device = device or get_device()
        self.tokenizer = _load_tokenizer(observer_name)
        check = _load_tokenizer(performer_name)
        if self.tokenizer.get_vocab() != check.get_vocab():
            raise ValueError("Binoculars needs two models with the same tokenizer.")
        self.observer = _load_lm(observer_name, self.device)
        self.performer = _load_lm(performer_name, self.device)
        self.max_length = max_length

    def _score_batch(self, texts):
        """Binoculars ratio as in the paper (LOW = AI)."""
        enc = self._encode(texts)
        obs = self.observer(**enc).logits                     # kept in half precision
        perf = self.performer(**enc).logits
        lengths = enc["attention_mask"].sum(1).tolist()
        vals = []
        for i, n in enumerate(lengths):                       # float32 maths one text at a time
            log_ppl = _seq_token_ce(perf[i], enc["input_ids"][i], n)
            x_ppl = _seq_cross_entropy(obs[i], perf[i], n)
            vals.append((log_ppl / x_ppl).item())
        del obs, perf
        return np.array(vals, dtype=np.float32)

    def raw_scores(self, texts, batch_size: int = 4) -> np.ndarray:
        return self._run(texts, batch_size)

    def score(self, texts, batch_size: int = 4) -> np.ndarray:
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