# Experiments plan

## Detector experiments (GPU, Kaggle)
| Run | Data | Balancing | Command |
|---|---|---|---|
| A | `raid_ratio1to1` | none | `train_detector.py --ratio 1 --balance none --run_name A_ratio1` |
| B | `raid_ratio1to3` | class weight | `train_detector.py --ratio 3 --balance class_weight --run_name B_ratio3_weighted` |
| C | `raid_ratio1to3` | oversample human | `train_detector.py --ratio 3 --balance oversample --run_name C_ratio3_oversample` |

Fair comparison: score all three on the **same** set (`predict.py --input raid_ratio1to3.parquet --split val`), then `compare_runs.py`.
Then score the HN test set with the best run → `scripts/analysis/calibrate.py`.
Metrics: AUROC, AP, TPR @ FPR = 1 %, breakdown by generator / domain / length.

## Big-data experiments (EC2 + S3 + Spark)
| ID | Question | Vary | Fixed | Script | Metric |
|---|---|---|---|---|---|
| E1 | Which storage format? | CSV / JSON / Parquet-snappy / Parquet-zstd | data (1 year), cluster | `benchmarks/e1_storage_formats.py` | size, scan time, projection time |
| E2 | Data scaling | 1, 2, 4, 8 years | cluster (3 workers) | `benchmarks/e2_data_scale.py` | runtime, rows/s |
| E3 | Resource scaling | 1, 2, 3, 4 workers | data (4 years) | `benchmarks/e3_workers.py` | runtime, speedup, efficiency |
| E4 | Inference cost | batch size, max_length, workers, CPU vs GPU | 20k texts | `benchmarks/e4_scoring_throughput.py` | texts/s, est. full-scoring time |

Every measurement: 3 repeats, report median; record instance type, cores, memory, Spark version in the CSV.

## Main result
`estimate_prevalence.py` → monthly share of AI text (comments vs self-posts), 95 % bootstrap CI,
control check p̂ ≈ 0 on 2019–2021, ChatGPT release (2022-11-30) marked on the plot.
