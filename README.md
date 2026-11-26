# hn-ai-text-prevalence

**Measuring the share of AI-generated text on Hacker News (2019–2026) with a RAID-trained detector and a Spark pipeline on AWS.**

Course project — *Big Data on Cloud Computing* (UIT – VNUHCM), team of 5.

- **Question:** since ChatGPT (Nov 2022), how much of what people write on Hacker News — comments and self-written posts (Ask HN / Show HN) — is AI-generated, month by month?
- **Detector:** RoBERTa fine-tuned on RAID (6 domains, no adversarial attacks, human:AI = 1:1 and 1:3).
- **Calibration:** self-made HN test set = real HN texts from 2019–2021 (human) + LLM-written versions; threshold at FPR = 1 %.
- **Estimation:** adjusted classify-and-count `p = (q − FPR) / (TPR − FPR)` with bootstrap 95 % CI.
- **Big data:** HN dump (~49M items, ~12 GB parquet) on S3, Spark standalone (Docker) on EC2; experiments on storage format, data size, number of workers, inference throughput.
- **Optional extension:** the same detector on arXiv abstracts (`scripts/arxiv_optional/`).

---

## Repository layout

```
hn-ai-text-prevalence/
├── README.md                     this file
├── config.py                     ALL paths + parameters (edit here, not inside scripts)
├── local_settings.example.py     template: copy to local_settings.py and set YOUR data folder (Drive)
├── requirements-spark.txt        packages for EC2 / Spark jobs
├── requirements-ml.txt           packages for GPU training (Kaggle / Colab)
├── .gitignore                    keeps local_settings.py, docs/proposal.md, caches out of git
│
├── src/                          reusable library code (imported by scripts, no CLI)
│   ├── text_utils.py             clean_text, word_count, stable_hash (shared by RAID and HN)
│   ├── hn_cleaning.py            clean_hn_html: HTML → plain text, drop quotes/code/URLs
│   ├── metrics.py                threshold_at_fpr, rates_at_threshold, AUROC/AP summary, breakdowns
│   ├── inference.py              load_detector, score_texts (length-sorted batching)
│   ├── estimation.py             classify_and_count, adjusted_count, bootstrap_ci
│   └── spark_utils.py            get_spark(): SparkSession with S3A configured
│
├── scripts/                      runnable steps, numbered in execution order
│   ├── check_paths.py            show resolved data paths and check the inputs exist (run first)
│   ├── raid/
│   │   ├── 01_prepare_raid.py    RAID train → clean → raid_ratio1to1 / raid_ratio1to3 (rules R1–R8)
│   │   └── 02_check_datasets.py  sanity report of the prepared files (counts, leakage, ratios)
│   ├── detector/
│   │   ├── train_detector.py     fine-tune RoBERTa (runs A/B/C), save model + val scores
│   │   ├── predict.py            score any parquet with a trained model (RAID val, HN test set)
│   │   ├── evaluate.py           metrics report for ONE prediction file
│   │   └── compare_runs.py       side-by-side table + ROC for several runs on the same set
│   ├── hn/
│   │   ├── 01_download_hn.py     download HN parquet 2019–2026 from Hugging Face (+ sync to S3)
│   │   ├── 02_eda_hn.py          Spark EDA per month (for the 5V section)
│   │   ├── 03_etl_hn.py          Spark ETL: clean HTML, filter, root story, partition → S3 clean
│   │   └── 04_sample_hn.py       stratified monthly sample → S3 sample
│   ├── testset/
│   │   ├── 01_select_hn_human.py      human seeds from 2019–2021
│   │   ├── 02_generate_ai_versions.py LLM versions (mode new / edit) on GPU
│   │   └── 03_build_hn_testset.py     merge + calibration/holdout split
│   ├── scoring/
│   │   └── score_hn_spark.py     score HN texts with the detector inside Spark (pandas_udf)
│   ├── analysis/
│   │   ├── calibrate.py          threshold at FPR 1 % on HN test set, TPR/FPR on holdout
│   │   ├── estimate_prevalence.py monthly AI share + bootstrap CI
│   │   └── plots.py              all figures for report/slides
│   ├── benchmarks/
│   │   ├── e1_storage_formats.py CSV vs JSON vs Parquet
│   │   ├── e2_data_scale.py      1 → 8 years of data
│   │   ├── e3_workers.py         1 → 4 Spark workers
│   │   └── e4_scoring_throughput.py detector texts/second (CPU vs GPU, batch, max_length)
│   └── arxiv_optional/
│       └── score_arxiv.py        OPTIONAL extension: arXiv abstracts
│
├── infra/                        cloud setup (see infra/README.md)
│   ├── setup_ec2.sh              install Docker, AWS CLI, venv on a fresh EC2
│   ├── Dockerfile                Spark 3.5.8 + Python deps image
│   ├── docker-compose.yml        Spark master + N workers (--scale spark-worker=N)
│   └── README.md
│
├── notebooks/                    thin Kaggle/Colab notebooks that call scripts (see notebooks/README.md)
├── docs/
│   ├── proposal.md               link to the proposal (git-ignored, local only)
│   ├── data_dictionary.md        every column of RAID, HN, clean/scored tables, HN test set
│   ├── experiments.md            detector runs A/B/C and big-data experiments E1–E4
│   └── literature.md             papers + datasets explained
│
├── data/  models/  outputs/      default storage location (empty, only .gitkeep) — normally
│                                 replaced by STORAGE_ROOT on Google Drive, see "Data location"
└── report/                       final report, slides, figures (committed)
```

`src/` = functions, `scripts/` = steps you run. Processing scripts write datasets; evaluation/metric scripts are separate files.

---

## Data location (Google Drive)

Code and data are separate. The repo holds only code; datasets, models and outputs live in **STORAGE_ROOT**,
normally a Google Drive for desktop folder shared by the team:

```
<Google Drive>/hn-ai-text-prevalence-storage/      ← STORAGE_ROOT
├── data/
│   ├── raw/hn/data/2019/2019-01.parquet ...        HN dump
│   ├── raw/raid/train.parquet                      RAID
│   ├── interim/   processed/                       written by the scripts
├── models/                                         written by train_detector.py
└── outputs/{predictions,reports,figures,benchmarks}/
```

Setup on each machine:
```bash
cp local_settings.example.py local_settings.py     # git-ignored, one per person
# edit STORAGE_ROOT, e.g. r"G:\My Drive\hn-ai-text-prevalence-storage"
#   (optional) HN_RAW_DIR / RAID_TRAIN_PARQUET if your files are elsewhere on Drive
python scripts/check_paths.py --create             # shows the resolved paths, checks the inputs
```
Alternatively set environment variables `HNAI_STORAGE_ROOT`, `HNAI_HN_RAW_DIR`, `HNAI_RAID_TRAIN_PARQUET`, `HNAI_S3_BUCKET`.

| Where | STORAGE_ROOT |
|---|---|
| Laptop (Windows / macOS) | Google Drive for desktop folder |
| Colab | `/content/drive/MyDrive/hn-ai-text-prevalence-storage` after `drive.mount("/content/drive")` |
| Kaggle | attach the files as a Kaggle dataset, set `HNAI_RAID_TRAIN_PARQUET` / `HNAI_STORAGE_ROOT=/kaggle/working` |
| EC2 (Spark) | not used — Spark reads/writes **S3** (`config.S3_*`); Google Drive is not reachable from EC2 |

Google Drive tips: mark `data/raw` **Available offline** (or use Mirror mode) — streamed files are downloaded on first read.
Do not point Spark output at Drive (thousands of part files to sync); Spark output goes to S3.

---

## Where each step runs

| Step | Machine | Why |
|---|---|---|
| RAID preparation | laptop or EC2 | pandas, ~1–2 GB RAM after column selection |
| Detector training, AI test-set generation | **Kaggle / Colab GPU** | needs a GPU; EC2 GPU instances are expensive |
| HN download, EDA, ETL, sampling, scoring, benchmarks | **EC2 + S3 + Spark** | the big-data part: 49M rows, scaling experiments |
| Calibration, prevalence, plots | laptop | inputs are small after aggregation |

---

## Run order

```bash
# 0. setup
pip install -r requirements-ml.txt            # laptop / Colab / Kaggle
cp local_settings.example.py local_settings.py && python scripts/check_paths.py --create
bash infra/setup_ec2.sh                        # EC2 only (see infra/README.md)
# edit config.py: TESTSET_GENERATORS

# 1. RAID → training data (reads RAID_TRAIN_PARQUET, writes STORAGE_ROOT/data/processed)
python scripts/raid/01_prepare_raid.py
python scripts/raid/02_check_datasets.py

# 2. detector (Kaggle GPU)
python scripts/detector/train_detector.py --ratio 1 --balance none         --run_name A_ratio1
python scripts/detector/train_detector.py --ratio 3 --balance class_weight --run_name B_ratio3_weighted
python scripts/detector/train_detector.py --ratio 3 --balance oversample   --run_name C_ratio3_oversample
# paths below are relative to STORAGE_ROOT
python scripts/detector/predict.py --model_dir $S/models/A_ratio1 --input $S/data/processed/raid_ratio1to3.parquet \
       --split val --output $S/outputs/predictions/A_ratio1__raid13_val.parquet   # repeat for B, C   (S=STORAGE_ROOT)
python scripts/detector/compare_runs.py --preds $S/outputs/predictions/*__raid13_val.parquet

# 3. HN on EC2
python scripts/hn/01_download_hn.py --sync_s3
spark-submit scripts/hn/02_eda_hn.py --input s3a://<bucket>/hacker-news/raw/data --s3
spark-submit scripts/hn/03_etl_hn.py
spark-submit scripts/hn/04_sample_hn.py

# 4. HN test set (local + Kaggle GPU)
python scripts/testset/01_select_hn_human.py
python scripts/testset/02_generate_ai_versions.py
python scripts/testset/03_build_hn_testset.py
python scripts/detector/predict.py --model_dir $S/models/<best> --input $S/data/processed/hn_testset.parquet \
       --output $S/outputs/predictions/<best>__hn_testset.parquet

# 5. scoring + results
spark-submit scripts/scoring/score_hn_spark.py --run <best>
python scripts/analysis/calibrate.py --run <best>
python scripts/analysis/estimate_prevalence.py --run <best>
python scripts/analysis/plots.py --run <best>

# 6. big-data experiments (E1–E4): see docs/experiments.md
```

---

## Status and ownership

| Area | Files | Owner | Status |
|---|---|---|---|
| Infra + benchmarks E1–E3 | `infra/*`, `scripts/benchmarks/e1–e3`, `src/spark_utils.py` | TV1 | infra drafted (to be verified on EC2), benchmarks TODO |
| HN data pipeline | `scripts/hn/*`, `src/hn_cleaning.py` | TV2 | download + EDA ready, ETL/sample TODO |
| RAID + detector + HN test set | `scripts/raid/*`, `scripts/detector/*`, `scripts/testset/*` | TV3 | RAID + detector ready, test set TODO |
| Scoring + calibration + E4 | `scripts/scoring/*`, `scripts/analysis/calibrate.py`, `e4`, `src/inference.py` | TV4 | TODO |
| Estimation, figures, report (+ optional arXiv) | `estimate_prevalence.py`, `plots.py`, `src/estimation.py`, `report/` | TV5 | `src/estimation.py` ready, rest TODO |

TODO scripts already have a fixed interface (arguments, inputs, outputs, steps in the docstring) and raise `NotImplementedError` until implemented.

## Ethics
Only aggregated statistics are reported; no HN username or individual text is labelled as AI in the report. Detector outputs are probabilistic and biased against some writers (e.g. non-native English) — discussed in Limitations.
#   h n - a i - t e x t - p r e v a l e n c e  
 