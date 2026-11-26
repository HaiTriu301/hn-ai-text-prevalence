# infra/ — AWS EC2 + S3 + Spark standalone (Docker Compose)

This folder is a **suggested** setup. If the EC2 owner builds the cluster differently (Spark installed directly, EMR, ...),
that is fine as long as the **contract** below holds — the rest of the repo only depends on the contract, not on Docker.

## Contract the cluster must satisfy

| # | Requirement | Why / who depends on it |
|---|---|---|
| 1 | `spark-submit` works against the cluster, Spark **3.5.x** | all Spark scripts: `scripts/hn/02–04`, `scripts/scoring/`, `scripts/benchmarks/e1–e4` |
| 2 | Spark can read/write `s3a://<bucket>/...` (hadoop-aws 3.3.4 + IAM role) | `src/spark_utils.py`, every path `config.S3_*` |
| 3 | Every worker has the Python packages in `requirements-spark.txt` (pandas, pyarrow, torch CPU, transformers) | `pandas_udf` code runs on workers: HTML cleaning (03_etl), detector scoring (score_hn_spark, e4) |
| 4 | Every worker can `import config` and `import src...` (repo on `PYTHONPATH`) | same as 3 — the UDFs call functions from `src/` |
| 5 | Number of workers can be changed (1 → 4) with fixed cores/memory per worker | experiment E3 |
| 6 | Instance type, cores, memory and Spark version are written down | every benchmark CSV records them |

## Files

| File | Meaning | Used by |
|---|---|---|
| `setup_ec2.sh` | One-time setup of a fresh Ubuntu EC2: Docker + Compose, AWS CLI v2, Python venv with `requirements-spark.txt` | EC2 owner, once |
| `Dockerfile` | Spark image (`spark:3.5.8-java17-python3`) + Python packages (contract 3) | `docker-compose.yml` |
| `docker-compose.yml` | 1 Spark master + N workers; repo mounted at `/workspace`, `PYTHONPATH=/workspace` (contract 4) | everyone who runs Spark jobs |

Related files outside this folder:

| File | Relation to the cluster |
|---|---|
| `requirements-spark.txt` | installed by `setup_ec2.sh` (driver venv) and by `Dockerfile` (workers) — keep `pyspark==3.5.8` equal to the image version |
| `src/spark_utils.py` | creates the SparkSession with S3A + IAM-role credentials (contract 2) |
| `config.py` → `S3_BUCKET`, `S3_HN_*`, `S3_MODELS` | where Spark jobs read and write on S3; set `S3_BUCKET` in `local_settings.py` on EC2 |
| `config.py` → local paths | **not used on EC2** (they point to Google Drive / local disk on laptops and Colab) |

## Quick start
```bash
# EC2: Ubuntu, attach an IAM role with S3 read/write on the team bucket
git clone <repo-url> hn-ai-text-prevalence && cd hn-ai-text-prevalence
bash infra/setup_ec2.sh                       # then log out / in
echo 'S3_BUCKET = "s3a://<bucket>"' > local_settings.py
docker compose -f infra/docker-compose.yml up -d --build --scale spark-worker=3
# Spark UI: http://<ec2-public-ip>:8080 — open the port only to your IP, or use an SSH tunnel

# smoke test (contract 1 + 2)
docker compose -f infra/docker-compose.yml exec spark-master \
  spark-submit --master spark://spark-master:7077 scripts/hn/02_eda_hn.py \
  --input s3a://<bucket>/hacker-news/raw/data/2024 --s3
```

## Getting the HN data onto S3
Download directly on EC2 (fast datacenter bandwidth) instead of uploading 12 GB from a laptop / Google Drive:
```bash
python scripts/hn/01_download_hn.py --sync_s3
```

## Known pitfalls
- **IAM role not visible inside containers.** With IMDSv2 and the default hop limit of 1, containers cannot reach the
  instance metadata service, so S3 access fails with "No AWS Credentials provided". Fix once:
  `aws ec2 modify-instance-metadata-options --instance-id <id> --http-put-response-hop-limit 2 --http-endpoint enabled`
- **Version mismatch.** `pyspark` in the driver venv must match the Spark version in the image (3.5.8).
- **Memory.** `SPARK_WORKER_CORES` × workers must fit the instance; default 2 cores / 4 GB per worker.

## Scaling experiment (E3)
Change `--scale spark-worker=N` (1, 2, 3, 4), restart, run `scripts/benchmarks/e3_workers.py` each time.
Keep `SPARK_WORKER_CORES` / `SPARK_WORKER_MEMORY` fixed so only the number of workers changes.

## Cost hygiene
Stop the instance when not running jobs; delete tmp prefixes on S3 after E1. Never commit AWS keys.
