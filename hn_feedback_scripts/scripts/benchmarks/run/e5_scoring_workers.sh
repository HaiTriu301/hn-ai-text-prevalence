#!/usr/bin/env bash
# E5 — does distributed SCORING scale with the number of Spark workers?
# E3 measures the ETL (shuffle-heavy self-joins: efficiency 0.68 at 4 workers). Scoring is the opposite case:
# every text is scored on its own, with no shuffle, so it should scale almost linearly. This script scores the
# same N rows with 1, 2, 3 (and 4) workers' worth of cores by capping spark.cores.max (2 cores per worker), so
# no worker has to be stopped. Output goes to a temporary S3 folder that is deleted at the end.
# Runs on: EC2 Spark cluster, ~20–40 min with the defaults
#   bash scripts/benchmarks/run/e5_scoring_workers.sh
#   E5_ROWS=3000 E5_CORES="2 4 6 8" E5_REPEATS=3 bash scripts/benchmarks/run/e5_scoring_workers.sh
source "$(dirname "$0")/common.sh"
start_log e5_scoring_workers

ROWS="${E5_ROWS:-2000}"
CORES_LIST="${E5_CORES:-2 4 6}"          # 2 cores per worker -> 1, 2, 3 workers
REPEATS="${E5_REPEATS:-3}"
CORES_PER_WORKER="${SPARK_WORKER_CORES:-2}"
TMP_NAME="e5_tmp_scoring"
OUT_CSV="outputs/benchmarks/e5_scoring_workers.csv"

if [[ ! -f models/B_ratio3_weighted/config.json ]]; then
  echo "--- downloading model B"
  aws s3 sync "$BUCKET_S3/models/B_ratio3_weighted/" models/B_ratio3_weighted/ --exclude "checkpoints/*" --only-show-errors
fi

check_idle
ALIVE="$(alive_workers)"
MAX_CORES=0; for c in $CORES_LIST; do (( c > MAX_CORES )) && MAX_CORES=$c; done
NEED=$(( (MAX_CORES + CORES_PER_WORKER - 1) / CORES_PER_WORKER ))
echo "alive workers: $ALIVE | largest run needs $NEED worker(s) of $CORES_PER_WORKER cores"
if (( ALIVE < NEED )); then
  echo "ERROR: start at least $NEED workers first (or lower E5_CORES)"; exit 1
fi

[[ -f "$OUT_CSV" ]] || echo "date,rows,cores_max,workers_used,repeat,seconds,rows_per_s" > "$OUT_CSV"
for cores in $CORES_LIST; do
  workers=$(( cores / CORES_PER_WORKER ))
  for r in $(seq 1 "$REPEATS"); do
    echo "--- cores.max=$cores ($workers worker(s)), repeat $r/$REPEATS, $ROWS rows"
    OUT="$(submit --conf spark.cores.max="$cores" --conf spark.executor.cores="$CORES_PER_WORKER" \
             scripts/scoring/score_hn_spark.py --detector roberta --run B_ratio3_weighted \
             --limit "$ROWS" --name "$TMP_NAME" --partitions $(( cores * 8 )) 2>&1 | tee /dev/stderr)"
    line="$(grep -oE 'BENCHMARK .*' <<< "$OUT" | tail -1)"
    secs="$(grep -oE 'seconds=[0-9,.]+' <<< "$line" | cut -d= -f2 | tr -d ,)"
    rate="$(grep -oE 'rows_per_s=[0-9.]+' <<< "$line" | cut -d= -f2)"
    if [[ -z "$secs" ]]; then echo "ERROR: no BENCHMARK line in the output"; exit 1; fi
    echo "$(date '+%Y-%m-%d %H:%M'),$ROWS,$cores,$workers,$r,$secs,$rate" >> "$OUT_CSV"
  done
done

echo "--- removing the temporary output"
aws s3 rm "$BUCKET_S3/hacker-news/scored/$TMP_NAME/" --recursive --only-show-errors || true
aws s3 rm "$BUCKET_S3/hacker-news/scored/${TMP_NAME}_export/" --recursive --only-show-errors || true

echo "--- median per worker count (speedup vs 1 worker)"
$PY - "$OUT_CSV" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
m = d.groupby("workers_used")[["seconds", "rows_per_s"]].median()
base = m["seconds"].iloc[0]
m["speedup"] = base / m["seconds"]
m["efficiency"] = m["speedup"] / (m.index / m.index[0])
print(m.round(2).to_string())
EOF

upload_results
echo "=== E5 done. CSV: $OUT_CSV  log: $LOG"
