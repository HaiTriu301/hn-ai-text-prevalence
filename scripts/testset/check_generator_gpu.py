"""
check_generator_gpu.py
======================
Quick check BEFORE step 5.3: can this machine run a generator model, how much GPU memory does it
use, and how fast is it? Loads the model (4-bit on GPU by default), generates a few HN-style
replies (mode=new) and rewrites (mode=edit) from built-in sample comments, then prints
peak VRAM, seconds per text and an estimate for the full share of seeds.

Owner : TV4 (run on every machine that will do 5.3)
Runs on: local NVIDIA GPU (CPU works for a smoke test with a tiny model and --no_4bit)

Usage:
  pip install bitsandbytes accelerate
  python scripts/testset/check_generator_gpu.py --model Qwen/Qwen3-4B-Instruct-2507
  python scripts/testset/check_generator_gpu.py --model microsoft/Phi-4-mini-instruct --n 20
  python scripts/testset/check_generator_gpu.py --model google/gemma-4-E2B-it --batch_size 2
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401

SAMPLES = [  # (story title, parent text, human comment) — short HN-like examples for the check only
    ("Ask HN: Which database do you use for side projects?",
     "I keep going back and forth between SQLite and Postgres for small projects. What do you use?",
     "SQLite until it hurts. Most side projects never get enough traffic to need anything else, and a "
     "single file is trivial to back up. When I outgrow it, migrating to Postgres takes an afternoon."),
    ("Show HN: A tiny static site generator in 300 lines",
     "Nice work! How does it handle incremental builds?",
     "It hashes every source file and only rebuilds pages whose inputs changed. For a few hundred pages "
     "the full build is under a second anyway, so I have not optimised it further."),
    ("The hidden cost of microservices",
     "We split our monolith into 40 services and regret it.",
     "The network is the expensive part nobody budgets for. Every call that used to be a function call "
     "is now a timeout, a retry policy and a dashboard. Start with modules, split only when teams block each other."),
    ("Ask HN: How do you keep up with papers?",
     "There are too many ML papers to read. How do you filter?",
     "I only read papers that two people I trust have independently recommended. It misses things, but "
     "the signal to noise ratio is much better than any feed I have tried."),
]

PROMPT_NEW = ("You are writing a comment on Hacker News.\nStory title: {title}\nComment you are replying to: "
              "{parent}\n\nWrite a reply of about {n} words. Write only the comment text, no preamble.")
PROMPT_EDIT = ("Polish the grammar and clarity of this Hacker News comment. Keep the meaning, tone and length. "
               "Return only the revised comment.\n\nComment: {text}")


def parse_args():
    p = argparse.ArgumentParser(description="Check that a generator model runs on this GPU.")
    p.add_argument("--model", required=True, help="Hugging Face id or local folder")
    p.add_argument("--n", type=int, default=12, help="number of texts to generate (half new, half edit)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--no_4bit", action="store_true", help="load in full/half precision instead of 4-bit")
    p.add_argument("--share", type=int, default=1670, help="seeds this machine will generate in 5.3 (for the estimate)")
    return p.parse_args()


def load(model_id: str, use_4bit: bool):
    """Return (tokenizer_or_processor, model, is_multimodal)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kwargs = {"device_map": "auto"} if torch.cuda.is_available() else {}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    elif torch.cuda.is_available():
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if "gemma-4" in model_id.lower():                      # Gemma 4 ships as a multimodal model
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs).eval()
        tok = getattr(proc, "tokenizer", proc)
        tok.padding_side = "left"
        return proc, model, True
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"                              # decoder-only batching needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    return tok, model, False


def build_prompts(n: int):
    prompts = []
    for i in range(n):
        title, parent, text = SAMPLES[i % len(SAMPLES)]
        if i % 2 == 0:
            prompts.append(("new", PROMPT_NEW.format(title=title, parent=parent, n=len(text.split()))))
        else:
            prompts.append(("edit", PROMPT_EDIT.format(text=text)))
    return prompts


def encode(handler, is_mm: bool, texts):
    tok = getattr(handler, "tokenizer", handler)
    if getattr(tok, "chat_template", None) or is_mm:
        if is_mm:
            msgs = [[{"role": "user", "content": [{"type": "text", "text": t}]}] for t in texts]
        else:
            msgs = [[{"role": "user", "content": t}] for t in texts]
        extra = {"enable_thinking": False}                 # Gemma 4 / Qwen3: no reasoning traces
        try:
            return handler.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, padding=True,
                                               return_dict=True, return_tensors="pt", **extra)
        except TypeError:
            return handler.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, padding=True,
                                               return_dict=True, return_tensors="pt")
    return tok(texts, return_tensors="pt", padding=True)   # models without a chat template (smoke tests)


def main():
    args = parse_args()
    use_4bit = torch.cuda.is_available() and not args.no_4bit
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | 4-bit: {use_4bit}")
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"GPU memory: {total:.1f} GB")
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    handler, model, is_mm = load(args.model, use_4bit)
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.0f}s")
    tok = getattr(handler, "tokenizer", handler)

    prompts = build_prompts(args.n)
    outputs, n_new_tokens = [], 0
    t0 = time.perf_counter()
    for start in range(0, len(prompts), args.batch_size):
        chunk = prompts[start:start + args.batch_size]
        enc = encode(handler, is_mm, [p for _, p in chunk]).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        n_new_tokens += int((gen != tok.pad_token_id).sum())
        for (mode, _), ids in zip(chunk, gen):
            outputs.append((mode, tok.decode(ids, skip_special_tokens=True).strip()))
        print(f"  {min(start + args.batch_size, len(prompts))}/{len(prompts)} texts")
    secs = time.perf_counter() - t0

    print("\n=== Samples ===")
    for mode, text in outputs[:4]:
        print(f"[{mode}] {text[:400]}\n")
    per_text = secs / len(outputs)
    print("=== Result ===")
    print(f"Generated {len(outputs)} texts, {n_new_tokens} new tokens in {secs:.0f}s "
          f"-> {per_text:.1f} s/text, {n_new_tokens / secs:.1f} tokens/s")
    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"Estimate for {args.share:,} seeds: about {per_text * args.share / 3600:.1f} hours")


if __name__ == "__main__":
    main()
