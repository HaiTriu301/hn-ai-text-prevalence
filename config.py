"""
config.py
=========
Central configuration shared by every script (paths + parameters).
Edit values here instead of inside scripts.

WHERE THE DATA LIVES
--------------------
Code (this repo) and data are kept apart. All datasets, models and outputs live under
STORAGE_ROOT, which can be any folder — e.g. a Google Drive for desktop folder:

    STORAGE_ROOT/
      data/raw/hn/data/YYYY/YYYY-MM.parquet   Hacker News dump
      data/raw/raid/train.parquet             RAID train split
      data/interim/  data/processed/          generated datasets
      models/                                 fine-tuned detectors
      outputs/{predictions,reports,figures,benchmarks}/

STORAGE_ROOT is resolved in this order:
  1. environment variable  HNAI_STORAGE_ROOT
  2. local_settings.py     (copy local_settings.example.py; git-ignored, one per team member)
  3. default: the repo folder itself
HN_RAW_DIR and RAID_TRAIN_PARQUET can be overridden the same way (HNAI_HN_RAW_DIR, ...)
if your Drive uses a different layout.

Run `python scripts/check_paths.py` to see the resolved paths and whether the files exist.
The S3 paths further below are used only by Spark jobs on EC2.
"""

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent      # repo folder (code)


def _load_local_settings():
    """Import local_settings.py from the repo root if it exists (no error if missing)."""
    path = ROOT / "local_settings.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("local_settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LOCAL = _load_local_settings()


def _setting(name: str, default):
    """Environment variable HNAI_<name>  >  local_settings.<name>  >  default."""
    env = os.environ.get(f"HNAI_{name}")
    if env:
        return env
    if _LOCAL is not None and getattr(_LOCAL, name, None):
        return getattr(_LOCAL, name)
    return default


# =============================================================================
# Paths (your machine / Google Drive)
# =============================================================================
STORAGE_ROOT = Path(_setting("STORAGE_ROOT", ROOT)).expanduser()

DATA_DIR = STORAGE_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
HN_RAW_DIR = Path(_setting("HN_RAW_DIR", RAW_DIR / "hn")).expanduser()   # contains data/YYYY/YYYY-MM.parquet
RAID_RAW_DIR = RAW_DIR / "raid"
INTERIM_DIR = DATA_DIR / "interim"         # intermediate outputs (HN seeds, generated texts, local HN copies)
PROCESSED_DIR = DATA_DIR / "processed"     # final datasets used by models / analysis

MODELS_DIR = STORAGE_ROOT / "models"
OUTPUTS_DIR = STORAGE_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"
BENCHMARKS_DIR = OUTPUTS_DIR / "benchmarks"

RAID_TRAIN_PARQUET = Path(_setting("RAID_TRAIN_PARQUET", RAID_RAW_DIR / "train.parquet")).expanduser()
RAID_CLEAN_PARQUET = PROCESSED_DIR / "raid_noattack_6dom_clean.parquet"
HN_TESTSET_PARQUET = PROCESSED_DIR / "hn_testset.parquet"
RAID_ATTACKED_VAL_PARQUET = PROCESSED_DIR / "raid_attacked_val.parquet"   # E5: attacked copies of val texts


def raid_ratio_path(k: int) -> Path:
    """Path of the RAID human:AI = 1:k dataset."""
    return PROCESSED_DIR / f"raid_ratio1to{k}.parquet"


# =============================================================================
# Paths (S3, used by Spark on EC2) — replace <bucket> with your bucket name
# =============================================================================
S3_BUCKET = _setting("S3_BUCKET", "s3a://<bucket>")
S3_HN_RAW = f"{S3_BUCKET}/hacker-news/raw"          # monthly parquet files as downloaded
S3_HN_CLEAN = f"{S3_BUCKET}/hacker-news/clean"      # output of scripts/hn/03_etl_hn.py
S3_HN_SAMPLE = f"{S3_BUCKET}/hacker-news/sample"    # output of scripts/hn/04_sample_hn.py
S3_HN_SCORED = f"{S3_BUCKET}/hacker-news/scored"    # output of scripts/scoring/score_hn_spark.py
S3_MODELS = f"{S3_BUCKET}/models"

# =============================================================================
# Hacker News processing
# =============================================================================
HN_REPO_ID = "open-index/hacker-news"   # Hugging Face dataset id
HN_DOWNLOAD_YEARS = list(range(2006, 2027))   # full dump on S3 (Volume, ETL, E1-E3)
HN_YEARS = list(range(2019, 2027))      # years analysed for AI prevalence
HN_CONTROL_YEARS = [2019, 2020, 2021]   # pre-ChatGPT years = human-only control period
HN_MIN_WORDS = 50                       # only texts with >= 50 words are scored
HN_SAMPLE_PER_MONTH = 10_000            # comments sampled per month (stratified)
HN_SCORE_PER_MONTH = 1_000              # phase 6: random rows per month of that sample that are scored
                                        # (every month 2019-2026 kept; 0 = score the whole sample)
HN_LENGTH_STRATA = [50, 100, 200, 10_000]   # word-count strata used for sampling (50-100, 100-200, 200+)
HN_ROOT_KINDS = ["ask_hn", "show_hn", "other"]   # type of the root story a comment belongs to
ITS_BREAK_MONTH = "2022-12"             # first full month after ChatGPT (released 2022-11-30)

# =============================================================================
# RAID preparation (scripts/raid/)
# =============================================================================
RAID_DOMAINS = ["reddit", "reviews", "news", "wiki", "abstracts", "books"]  # [R1]
RAID_RATIOS = [1, 3]              # [R7] AI texts per human text
MIN_WORDS, MAX_WORDS = 30, 1000   # [R3] length limits in words
VAL_PERCENT = 10                  # [R8] % of sources assigned to validation
SEED = 42

RAID_COLUMNS = ["id", "source_id", "model", "decoding", "repetition_penalty",
                "attack", "domain", "generation"]

# =============================================================================
# Self-made Hacker News test set (scripts/testset/)
# =============================================================================
TESTSET_N_HUMAN = 5_000                 # human comments from the control years
TESTSET_N_AI = 5_000                    # comments rewritten / generated by LLMs
TESTSET_GENERATORS = ["Qwen/Qwen3-4B-Instruct-2507",
                      "microsoft/Phi-4-mini-instruct"]   # same list, same order on every machine (seed -> model hash)
TESTSET_MODES = ["new", "edit"]         # new = write a new reply; edit = only polish the original
TESTSET_CALIBRATION_SHARE = 0.5         # half for threshold calibration, half held out for final evaluation

# =============================================================================
# Detector training / inference (scripts/detector/)
# =============================================================================
BASE_MODEL = "FacebookAI/roberta-base"  # Hugging Face model id or a local folder
MAX_LENGTH = 256
EPOCHS = 2
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06

# Zero-shot detectors (scripts/detector/zero_shot_predict.py). Scores are oriented so that
# HIGHER = MORE LIKELY AI for every detector, so all metric code works unchanged.
PERPLEXITY_MODEL = "openai-community/gpt2"            # baseline: low perplexity -> AI
# Binoculars was evaluated in phase 2 (RAID) and on the HN test set only; it is NOT used for the HN
# prevalence (phases 6-7): too heavy for the CPU cluster, and its Qwen models share a family with a
# test-set generator. Kept so the phase 2 results can be reproduced.
BINOCULARS_OBSERVER = "Qwen/Qwen2.5-0.5B"             # Binoculars pair: must share one tokenizer
BINOCULARS_PERFORMER = "Qwen/Qwen2.5-0.5B-Instruct"
ZERO_SHOT_MAX_LENGTH = 256
DETECTORS = ["roberta", "perplexity"]   # detectors used for the HN prevalence (phases 6-7)

# =============================================================================
# Evaluation and prevalence estimation (scripts/detector/, scripts/analysis/)
# =============================================================================
TARGET_FPR = 0.01                        # threshold chosen so that 1% of human texts are flagged
LENGTH_BUCKETS = [0, 50, 100, 200, 400, 10_000]
BOOTSTRAP_ROUNDS = 1_000                 # for 95% confidence intervals
