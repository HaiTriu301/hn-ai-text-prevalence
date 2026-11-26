# notebooks/

Thin notebooks that only **call the scripts** (no logic lives here), so GPU work on Kaggle/Colab runs the exact same code as the repo.

| Notebook (to create) | Owner | Runs on | What it does |
|---|---|---|---|
| `kaggle_train_detector.ipynb` | TV3 | Kaggle GPU (T4/P100) | `git clone` repo → install `requirements-ml.txt` → attach RAID ratio files as a Kaggle dataset → run `scripts/detector/train_detector.py` for runs A/B/C → `predict.py --split val` → download `models/` and `outputs/predictions/` |
| `kaggle_generate_testset.ipynb` | TV3 | Kaggle GPU | run `scripts/testset/02_generate_ai_versions.py` per generator, with checkpoints |
| `eda_hn.ipynb` | TV2 | local | read `outputs/reports/hn_eda/by_month.csv` and explore (charts for the 5V section) |

Rule: if a cell grows beyond ~10 lines of logic, move it into `scripts/` or `src/`.
