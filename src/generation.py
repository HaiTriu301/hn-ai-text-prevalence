"""
src/generation.py
=================
Shared helpers for step 5.3 (AI versions of HN texts): model loading on a small GPU,
chat-template encoding, prompts, deterministic seed assignment and output clean-up.

Used by scripts/testset/02_generate_ai_versions.py and scripts/testset/check_generator_gpu.py.
"""

from __future__ import annotations

import re

import torch

from src.text_utils import clean_text, stable_hash, word_count

# -----------------------------------------------------------------------------
# Prompts
# -----------------------------------------------------------------------------
PROMPT_NEW_COMMENT = (
    "You are writing a comment on Hacker News.\n"
    "Story title: {title}\n"
    "Comment you are replying to:\n{parent}\n\n"
    "Write a reply of about {n} words in the usual Hacker News style. "
    "Write only the comment text: no greeting, no preamble, no title, no quotation marks."
)
PROMPT_NEW_POST = (
    "You are writing the text of a Hacker News post titled: {title}\n\n"
    "Write the post body, about {n} words, in the usual Hacker News style. "
    "Write only the body text: no title, no preamble, no quotation marks."
)
PROMPT_EDIT = (
    "Polish the grammar, wording and clarity of this Hacker News {what}. "
    "Keep the meaning, the tone and the length (do not shorten it). "
    "Return only the revised text, with no preamble and no quotation marks.\n\n{text}"
)


def truncate_words(text: str, max_words: int) -> str:
    words = (text or "").split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def _s(value) -> str:
    """None / NaN / numbers -> clean string ('' when missing)."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def build_prompt(mode: str, row: dict, parent_max_words: int = 300, min_target_words: int = 65) -> str:
    """Prompt for one seed. `row` needs text_clean, n_words, kind, story_title, parent_text.
    mode=new asks for at least `min_target_words` words: models tend to write a bit less than asked,
    and outputs under HN_MIN_WORDS (50) are rejected, which would empty the shortest length stratum."""
    kind = _s(row.get("kind")) or "comment"
    title = _s(row.get("story_title")) or "(untitled)"
    text = _s(row.get("text_clean"))
    n = max(int(row.get("n_words") or word_count(text)), min_target_words)
    parent = _s(row.get("parent_text"))
    if mode == "edit":
        return PROMPT_EDIT.format(what="post" if kind != "comment" else "comment", text=text)
    if kind != "comment" or not parent:
        return PROMPT_NEW_POST.format(title=title, n=n)
    return PROMPT_NEW_COMMENT.format(title=title, n=n, parent=truncate_words(parent, parent_max_words))


# -----------------------------------------------------------------------------
# Deterministic assignment of seeds to generators and modes
# -----------------------------------------------------------------------------
def assign_generator(seed_id, generators: list[str]) -> str:
    """Every seed goes to exactly one generator; the same on every machine (depends only on the id
    and on the ORDER of config.TESTSET_GENERATORS, which must therefore be identical for everyone)."""
    return generators[stable_hash(f"gen:{seed_id}") % len(generators)]


def assign_mode(seed_id, modes: list[str]) -> str:
    return modes[stable_hash(f"mode:{seed_id}") % len(modes)]


def slug(model_id: str) -> str:
    """'Qwen/Qwen3-4B-Instruct-2507' -> 'qwen3-4b-instruct-2507' (for file names)."""
    return re.sub(r"[^a-z0-9.-]+", "-", model_id.split("/")[-1].lower()).strip("-")


# -----------------------------------------------------------------------------
# Output clean-up and checks
# -----------------------------------------------------------------------------
_PREAMBLE = re.compile(
    r"^\s*(sure|certainly|of course|okay|ok|absolutely)?[!,.]?\s*"
    r"((here('s| is| are)|below is)[^:\n]{0,80}:)\s*", flags=re.IGNORECASE)
_LABEL = re.compile(r"^\s*(reply|comment|revised (comment|text|post)|post|body)\s*:\s*", flags=re.IGNORECASE)
_REFUSAL = re.compile(r"\b(as an ai\b|i can(no|')t (help|assist|write)|i'm sorry, but|i am unable to)", re.IGNORECASE)


def postprocess(text: str) -> str:
    """Strip chat preambles ('Sure! Here is the comment:'), labels and wrapping quotes, then clean_text()."""
    s = (text or "").strip()
    s = re.sub(r"<think>.*?</think>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = _PREAMBLE.sub("", s, count=1)
    s = _LABEL.sub("", s, count=1)
    s = s.strip().strip('"“”').strip()
    return clean_text(s)


def check_output(text: str, min_words: int, max_words: int) -> tuple[bool, str]:
    if not text:
        return False, "empty"
    if _REFUSAL.search(text[:200]):
        return False, "refusal"
    n = word_count(text)
    if n < min_words:
        return False, "too_short"
    if n > max_words:
        return False, "too_long"
    return True, ""


# -----------------------------------------------------------------------------
# Model loading and encoding
# -----------------------------------------------------------------------------
def load_generator(model_id: str, use_4bit: bool = True):
    """Return (handler, model, tokenizer, is_multimodal). 4-bit nf4 on GPU keeps 4B models under ~4 GB."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    kwargs = {"device_map": "auto"} if cuda else {}
    half = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16)
    if use_4bit and cuda:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=half)
    elif cuda:
        kwargs["dtype"] = half

    if "gemma-4" in model_id.lower():              # Gemma 4 is published as a multimodal model
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        handler = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs).eval()
        tok = getattr(handler, "tokenizer", handler)
        mm = True
    else:
        handler = tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        mm = False
    tok.padding_side = "left"                      # decoder-only batch generation needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return handler, model, tok, mm


def encode_chat(handler, tok, is_mm: bool, prompts: list[str]):
    """Batch-encode user prompts with the model's chat template (thinking disabled where supported)."""
    if getattr(tok, "chat_template", None) or is_mm:
        if is_mm:
            msgs = [[{"role": "user", "content": [{"type": "text", "text": p}]}] for p in prompts]
        else:
            msgs = [[{"role": "user", "content": p}] for p in prompts]
        kw = dict(add_generation_prompt=True, tokenize=True, padding=True, return_dict=True, return_tensors="pt")
        try:
            return handler.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            return handler.apply_chat_template(msgs, **kw)
    return tok(prompts, return_tensors="pt", padding=True)      # tiny test models without a template


@torch.inference_mode()
def generate_batch(handler, model, tok, is_mm: bool, prompts: list[str], max_new_tokens: int,
                   temperature: float = 0.7, top_p: float = 0.95) -> list[str]:
    enc = encode_chat(handler, tok, is_mm, prompts).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                         temperature=temperature, top_p=top_p, pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(ids, skip_special_tokens=True) for ids in gen]
