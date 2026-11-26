"""
local_settings.example.py
=========================
Copy this file to `local_settings.py` (git-ignored) and set the paths of YOUR machine.
Only set what you need; anything left out falls back to the defaults in config.py.

Typical values for STORAGE_ROOT
  Windows, Google Drive for desktop : r"G:\\My Drive\\hn-ai-text-prevalence-storage"
  macOS,   Google Drive for desktop : "~/Library/CloudStorage/GoogleDrive-<you>@gmail.com/My Drive/hn-ai-text-prevalence-storage"
  Google Colab (after drive.mount)  : "/content/drive/MyDrive/hn-ai-text-prevalence-storage"
  EC2 / plain local disk            : leave unset -> the repo folder is used

Check the result with:  python scripts/check_paths.py
"""

# Folder that contains data/, models/, outputs/
STORAGE_ROOT = r"G:\My Drive\hn-ai-text-prevalence-storage"

# Optional: only if your Drive layout differs from STORAGE_ROOT/data/raw/...
# HN_RAW_DIR = r"G:\My Drive\datasets\hacker-news"            # folder that contains data/YYYY/YYYY-MM.parquet
# RAID_TRAIN_PARQUET = r"G:\My Drive\datasets\raid\train.parquet"

# Optional: S3 bucket used by Spark jobs on EC2
# S3_BUCKET = "s3a://my-team-bucket"
