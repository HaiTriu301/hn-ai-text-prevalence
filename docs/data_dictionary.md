# Data dictionary

> All `data/...`, `models/...`, `outputs/...` paths below are relative to **STORAGE_ROOT** (see README → Data location).

## 1. RAID — `data/raw/raid/train.parquet` (Dugan et al., ACL 2024)
| Column | Meaning |
|---|---|
| `id` | unique id of this row (one text) |
| `adv_source_id` | id of the row this attacked text was derived from (= `id` when `attack = none`) |
| `source_id` | id of the original **human** text; all AI texts written for the same title share it |
| `model` | `human` or the generator name (gpt4, chatgpt, llama-chat, mistral, ...) |
| `decoding` | `greedy` / `sampling` (null for human) |
| `repetition_penalty` | `yes` / `no` (null for human) |
| `attack` | `none` or one of 11 adversarial edits (homoglyph, paraphrase, ...) — applied to human AND AI rows |
| `domain` | abstracts, books, news, poetry, recipes, reddit, reviews, wiki (+ code, czech, german in extra splits) |
| `title`, `prompt` | title given to the generator; prompt used |
| `generation` | the text itself |

We keep: 6 domains, `attack = none`, 30–1000 words → `raid_noattack_6dom_clean.parquet` → `raid_ratio1to1.parquet`, `raid_ratio1to3.parquet`.
Columns of the ratio files: `id, source_id, model, domain, text, label (0 human / 1 AI), n_words, split (train | val)`.

## 2. Hacker News — `data/raw/hn/data/YYYY/YYYY-MM.parquet` (open-index/hacker-news)
| Column | Meaning |
|---|---|
| `id` | item id |
| `type` | 1 = story, 2 = comment (also job / poll / pollopt) |
| `by` | username (**never reported** — only aggregates) |
| `time` | creation timestamp |
| `text` | HTML body (comments; self-posts such as Ask HN / Show HN) |
| `title`, `url`, `score` | story fields (score only for stories) |
| `parent` | parent item id (for comments) |
| `kids` | child ids |
| `deleted`, `dead` | removed / killed items (dropped) |

Clean table (`S3_HN_CLEAN`, from `03_etl_hn.py`): `id, kind, time, year, month, root_story_id, depth, text_clean, n_words, story_title`.
Scored table (`S3_HN_SCORED/<run>`): `id, kind, year, month, n_words, stratum, score`.

## 3. HN test set — `data/processed/hn_testset.parquet`
`text, label, kind, generator, mode (human | new | edit), n_words, seed_id, split (calibration | holdout)`.
