"""
02_generate_ai_versions.py   (step 5.3)
==========================
Write AI versions of the seed texts with ONE generator model. Every seed is assigned to exactly one
model of config.TESTSET_GENERATORS and one mode of config.TESTSET_MODES (deterministic hash of its id),
so several people can run different models at the same time without overlap:
  mode = new  : the model writes its own reply to the same parent comment / story  (fully AI-written)
  mode = edit : the model polishes the human seed text                              (AI-assisted writing)

Owner : TV4 (+ helpers with a GPU)
Runs on: local NVIDIA GPU, model loaded in 4-bit (bitsandbytes). Resumable: rerun the same command after
         a crash and it continues where it stopped.

Input : data/interim/hn_human_seed.parquet  (rows with role == "seed")
Output: data/interim/hn_ai_generated__<model>.parquet
        seed_id, generator, mode, kind, prompt, text_raw, text_clean, n_words, ok, reason

Usage:
  python scripts/testset/02_generate_ai_versions.py --generator Qwen/Qwen3-4B-Instruct-2507 --limit 20   # try first
  python scripts/testset/02_generate_ai_versions.py --generator Qwen/Qwen3-4B-Instruct-2507
  python scripts/testset/02_generate_ai_versions.py --list        # how many seeds each model gets
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                    # noqa: E402
from src.generation import (assign_generator, assign_mode, build_prompt, check_output,  # noqa: E402
                            generate_batch, load_generator, postprocess, slug)
from src.text_utils import word_count                                 # noqa: E402

OUT_COLUMNS = ["seed_id", "generator", "mode", "kind", "prompt", "text_raw", "text_clean", "n_words", "ok", "reason"]


def parse_args():
    p = argparse.ArgumentParser(description="Step 5.3: generate AI versions of HN seeds with one model.")
    p.add_argument("--generator", help="one model id from config.TESTSET_GENERATORS")
    p.add_argument("--seeds", default=str(C.INTERIM_DIR / "hn_human_seed.parquet"))
    p.add_argument("--out", default=None, help="default: data/interim/hn_ai_generated__<model>.parquet")
    p.add_argument("--list", action="store_true", help="only print how many seeds each model / mode gets")
    p.add_argument("--limit", type=int, default=None, help="generate only the first N seeds (testing)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=400, help="upper bound; per batch it follows seed length")
    p.add_argument("--parent_max_words", type=int, default=300)
    p.add_argument("--min_words", type=int, default=C.HN_MIN_WORDS)
    p.add_argument("--max_words", type=int, default=C.MAX_WORDS)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--allow_unlisted", action="store_true", help="allow a model not in config (testing)")
    return p.parse_args()


def save_rows(rows: list, out: Path) -> None:
    """Write to a temporary file, then swap it in. A crash, Ctrl+C or a Google Drive sync lock during the
    write never leaves a broken output file (the previous complete file stays until the swap)."""
    tmp = out.with_name(out.name + ".tmp")
    pd.DataFrame(rows, columns=OUT_COLUMNS).to_parquet(tmp, index=False)
    for attempt in range(20):
        try:
            os.replace(tmp, out)
            return
        except PermissionError:          # Drive for desktop may hold the file for a few seconds while syncing
            time.sleep(3)
    sys.exit(f"ERROR: could not replace {out} (file locked). Progress is in {tmp}; rename it to {out.name} and rerun.")


def load_done(out: Path) -> pd.DataFrame:
    """Rows already generated (for resuming)."""
    if not out.exists():
        return pd.DataFrame(columns=OUT_COLUMNS)
    try:
        return pd.read_parquet(out)
    except Exception as e:
        sys.exit(f"ERROR: cannot read {out} ({e}). If {out.name}.tmp exists, rename it to {out.name} and rerun.")


def generate_safe(handler, model, tok, mm, prompts: list, max_new: int) -> list:
    """Generate a batch; on GPU out-of-memory retry one by one; a text that still does not fit gets None."""
    try:
        return generate_batch(handler, model, tok, mm, prompts, max_new)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
    texts = []
    for p in prompts:
        try:
            texts += generate_batch(handler, model, tok, mm, [p], max_new)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            texts.append(None)
    return texts


def assigned_seeds(seeds: pd.DataFrame) -> pd.DataFrame:
    gens = list(C.TESTSET_GENERATORS)
    if not gens:
        sys.exit("ERROR: config.TESTSET_GENERATORS is empty. Fill it in (same list, same order, on every machine).")
    s = seeds[seeds["role"] == "seed"].copy()
    s["generator"] = s["id"].map(lambda i: assign_generator(i, gens))
    s["mode"] = s["id"].map(lambda i: assign_mode(i, list(C.TESTSET_MODES)))
    return s


def main():
    args = parse_args()
    seeds = assigned_seeds(pd.read_parquet(args.seeds))
    if args.list or not args.generator:
        print(seeds.groupby(["generator", "mode"]).size().unstack(fill_value=0).to_string())
        print(f"total seeds: {len(seeds):,}")
        return
    if args.generator not in C.TESTSET_GENERATORS and not args.allow_unlisted:
        sys.exit(f"ERROR: {args.generator} is not in config.TESTSET_GENERATORS {C.TESTSET_GENERATORS}")

    todo = seeds[seeds["generator"] == args.generator] if not args.allow_unlisted else seeds.copy()
    out = Path(args.out or C.INTERIM_DIR / f"hn_ai_generated__{slug(args.generator)}.parquet")
    done = load_done(out)
    todo = todo[~todo["id"].isin(set(done["seed_id"].astype(str)))]
    if args.limit:
        todo = todo.head(max(0, args.limit - len(done)))
    print(f"{args.generator}: {len(todo):,} seeds to generate ({len(done):,} already done) -> {out}")
    if todo.empty:
        print("Nothing to do.")
        return

    torch.manual_seed(C.SEED)
    handler, model, tok, mm = load_generator(args.generator, use_4bit=not args.no_4bit)
    todo = todo.sort_values("n_words").to_dict("records")        # similar lengths per batch
    rows, t0 = list(done.to_dict("records")), time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(todo), args.batch_size):
        batch = todo[start:start + args.batch_size]
        prompts = [build_prompt(r["mode"], r, args.parent_max_words) for r in batch]
        longest = max(int(r["n_words"]) for r in batch)
        max_new = int(min(args.max_new_tokens, 1.6 * 1.4 * longest + 32))   # ~1.4 tokens per word, 60 % slack
        texts = generate_safe(handler, model, tok, mm, prompts, max_new)
        for r, p, raw in zip(batch, prompts, texts):
            if raw is None:                 # did not fit in GPU memory even alone
                raw, clean, ok, reason = "", "", False, "oom"
            else:
                clean = postprocess(raw)
                ok, reason = check_output(clean, args.min_words, args.max_words)
            rows.append({"seed_id": str(r["id"]), "generator": args.generator, "mode": r["mode"],
                         "kind": r.get("kind"), "prompt": p, "text_raw": raw, "text_clean": clean,
                         "n_words": word_count(clean), "ok": ok, "reason": reason})
        n_new = len(rows) - len(done)
        if n_new % args.save_every < args.batch_size or start + args.batch_size >= len(todo):
            save_rows(rows, out)
            rate = (time.perf_counter() - t0) / n_new
            left = (len(todo) - n_new) * rate / 60
            ok_share = np.mean([x["ok"] for x in rows])
            print(f"  {n_new:,}/{len(todo):,}  {rate:.1f} s/text  ~{left:.0f} min left  ok {ok_share:.0%}  (saved)")

    save_rows(rows, out)
    res = pd.DataFrame(rows, columns=OUT_COLUMNS)
    print(res.groupby(["mode", "ok"]).size().unstack(fill_value=0).to_string())
    print("rejected:", res.loc[~res["ok"], "reason"].value_counts().to_dict())
    print(f"Written: {out}")


if __name__ == "__main__":
    main()