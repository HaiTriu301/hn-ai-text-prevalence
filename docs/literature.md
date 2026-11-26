# Background: Measuring AI-Generated Text on Hacker News

> Purpose: help the whole team understand (1) the papers this project builds on, (2) which dataset each paper uses and what it means, and (3) **what the Hacker News dataset looks like and how we use it**.

---

## Contents

1. [Overview: dataset ↔ paper ↔ role in the project](#1-overview)
2. [Papers we build on](#2-papers-we-build-on)
3. [Datasets and what they mean](#3-datasets-and-what-they-mean)
   - 3.1 [Hacker News (detailed)](#31-hacker-news--the-data-we-measure)
   - 3.2 [RAID](#32-raid--the-data-we-train-the-detector-on)
   - 3.3 [Self-made HN test set](#33-self-made-hn-test-set--the-data-we-calibrate-on)
   - 3.4 [arXiv (optional extension)](#34-arxiv-metadata--optional-extension)
4. [Research gap (updated)](#4-research-gap-updated)
5. [Sources](#5-sources)

---

## 1. Overview

The project uses **4 groups of data**, each with one role. The key point: **Hacker News is the data we MEASURE, not the data we TRAIN on.**

| Dataset | Used in which paper | Role in this project | Required? |
|---|---|---|---|
| **Hacker News** (open-index/hacker-news) | *"That's AI Slop, You Bot!"* (2026) uses HN comments to study **users accusing each other of using AI**, not to measure AI prevalence | ③ **Measurement target**: monthly share of comments / posts that look AI-generated | ✅ |
| **RAID** | RAID (Dugan et al., ACL 2024) — the paper that introduces it | ① **Train + evaluate the detector** | ✅ |
| **Self-made HN test set** | Not available — we build it, following Brooks et al. (2024) who calibrate on pre-ChatGPT data | ② **Calibrate** the detector for the HN domain (measure FPR, TPR) | ✅ |
| **arXiv metadata** (Kaggle) | Liang et al. (2024) measure arXiv; a 2026 paper uses this exact Kaggle snapshot | ④ **Validate the pipeline** against published results | ⬜ Optional |

Data flow:

```
                ┌──────────────┐
                │    RAID      │  (labelled human + AI texts)
                └──────┬───────┘
                       │ ① train
                       ▼
                ┌──────────────┐        ┌───────────────────────────┐
                │   Detector   │◄───────│ Self-made HN test set     │
                │ RoBERTa/PPL/ │   ②    │ (HN 2019–2021 + AI        │
                │  Binoculars  │ cali-  │  rewrites)                │
                └──────┬───────┘ brate  └───────────────────────────┘
                       │ ③ score
                       ▼
┌───────────────────────────────┐      ┌─────────────────────────────┐
│ Hacker News 2019–2026         │─────►│ Monthly AI share            │
│ (comments + self-posts)       │      │ + confidence intervals      │
└───────────────────────────────┘      └─────────────────────────────┘
          (④ arXiv runs through the same pipeline as a check — optional)
```

---

## 2. Papers we build on

Three groups. For each paper: **dataset**, **method**, **main results**, and **what we take from it**.

### Group A — Measuring AI text on a platform (closest to this project)

#### A1. ⭐ La Cava, Aiello & Tagarelli — *Machines in the Crowd? Measuring the Footprint of Machine-Generated Text on Reddit* (2025)
- **Link:** https://arxiv.org/abs/2510.07226
- **Dataset:** Reddit, from the PushShift dump, Jan 2022 – Dec 2024, 51 subreddits. About 38M comments before filtering; about 9M after keeping texts ≥ 250 tokens.
- **Method:** zero-shot detector **Fast-DetectGPT** with a very conservative threshold (τ = 0.99) to limit false positives. **No labelled validation set on Reddit** — the authors rely on the detector's published benchmark results.
- **Main results:**
  - AI text is still rare overall but uneven: some communities and months reach about 9%.
  - First clear increase in Nov 2022 (ChatGPT release), further jumps with GPT-4 and the 2024 models, then a plateau.
  - AI text receives similar, sometimes higher, engagement than human text.
- **What we take:** the **closest design template**; only the platform differs (Reddit vs HN). We **address the weaknesses they report**:
  - no validation set on the platform itself → we build an HN test set (section 3.3);
  - one detector, one threshold → we calibrate the threshold on HN data and report confidence intervals;
  - the engagement question (upvotes, replies) can be compared directly with their Reddit results.

#### A2. Brooks, Eggert & Peskoff — *The Rise of AI-Generated Content in Wikipedia* (WikiNLP 2024)
- **Link:** https://arxiv.org/abs/2410.08044 · Code: https://github.com/brooksca3/wiki_collection
- **Dataset:** newly created Wikipedia articles from the "New Pages" feed, Aug 2024, compared with articles created before Mar 2022; 4 languages (English, German, French, Italian).
- **Method:** two detectors (GPTZero — commercial, and **Binoculars** — open source). **Threshold calibrated so that FPR = 1% on pre-GPT-3.5 articles.**
- **Main results:** more than 5% of new English Wikipedia articles are flagged as AI-generated; other languages lower. Flagged articles tend to be low quality or promotional.
- **What we take:** **the threshold-calibration procedure** (FPR = 1% on pre-ChatGPT data).

#### A3. Liang et al. — *Mapping the Increasing Use of LLMs in Scientific Papers* (2024)
- **Link:** https://arxiv.org/abs/2404.01268
- **Dataset:** 950,965 papers from arXiv, bioRxiv and Nature journals, Jan 2020 – Feb 2024.
- **Method:** a statistical framework that **estimates prevalence at the corpus level** (no per-document classification).
- **Main results:** Computer Science grows fastest, up to 17.5%; Mathematics and Nature lowest, up to 6.3%.
- **What we take:** (1) estimate a corpus-level share instead of counting individual texts; (2) **reference numbers for the optional arXiv check**.

#### A4. Liang et al. — *The Widespread Adoption of Large Language Model-Assisted Writing Across Society* (2025)
- **Link:** https://arxiv.org/abs/2502.09747
- **Dataset:** consumer financial complaints, corporate press releases, job postings, UN press releases.
- **What we take:** cross-domain numbers for the discussion ("is HN higher or lower than other domains?").

#### A5. Related HN work (context, not foundations)
- ***"That's AI Slop, You Bot!" Studying Accusations, Evidence, and Credibility in Online Discourse Towards LLM-Generated Comments*** (2026) — https://arxiv.org/abs/2606.12073
  Analyses 25M HN and Reddit comments (2023–2026) but studies **users accusing others of being AI**, not the share of AI text. → Useful for motivation: the HN community cares about this.
- **Blog "How much of HN is AI?"** (lcamtuf) — uses the commercial detector Pangram on **articles linked from the HN front page** (external pages), not comments. → Not academic, but shows the question is of current interest.

### Group B — Detectors (deep-learning part)

#### B1. Dugan et al. — *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors* (ACL 2024)
- **Link:** https://aclanthology.org/2024.acl-long.674 · Code: https://github.com/liamdugan/raid
- **Dataset:** RAID (section 3.2).
- **Main result:** current detectors are **not robust** to adversarial attacks or changes in decoding.
- **What we take:** training data for the detector + its known limits (risk section).

#### B2. Hans et al. — *Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text* (ICML 2024)
- **Link:** https://proceedings.mlr.press/v235/hans24a.html · Code: https://github.com/ahans30/Binoculars
- **Idea:** compare perplexity under two LLMs ("observer" and "performer"); **no training needed**. Reports > 90% detection of ChatGPT text at 0.01% FPR on their test sets.
- **What we take:** a zero-shot reference detector (also used by A2).

#### B3. Bao et al. — *Fast-DetectGPT* (ICLR 2024)
- **Link:** https://arxiv.org/abs/2310.05130
- **Idea:** fast version of DetectGPT; measures conditional probability curvature with a small LM.
- **What we take:** the detector used by the Reddit paper (A1) — optional extra detector for a direct comparison with A1.

#### B4. Mitchell et al. — *DetectGPT* (ICML 2023) — theoretical basis of B3
- **Link:** https://arxiv.org/abs/2301.11305

### Group C — Limits and bias

#### C1. Liang et al. — *GPT detectors are biased against non-native English writers* (Patterns 2023)
- **Link:** https://arxiv.org/abs/2304.02819
- **Dataset:** TOEFL essays by non-native writers and US 8th-grade essays.
- **Main result:** more than half of the TOEFL essays were wrongly flagged as AI, because detectors rely on perplexity.
- **What we take:** why the threshold must be **calibrated on HN data itself**, and material for the limitations section.

### Suggested reading order

| Order | Paper | Who reads it carefully |
|---|---|---|
| 1 | A1 — Reddit (closest template) | **Everyone** |
| 2 | A2 — Wikipedia (calibration) | **Everyone** |
| 3 | B1 — RAID | TV3, TV4 |
| 4 | B2 — Binoculars, B3 — Fast-DetectGPT | TV3 |
| 5 | A3, A4 — Liang et al. | TV5 |
| 6 | C1 — bias | TV3, TV5 |

---

## 3. Datasets and what they mean

### 3.1 Hacker News — the data we measure

#### What is Hacker News?
Hacker News (news.ycombinator.com) is Y Combinator's tech forum. Users **submit stories** (usually a link to an article/blog, or a self-written question), others **comment** and **reply to comments**, forming **discussion trees**.

#### "Item" — the only unit of data
In the dataset **everything is an "item"**, one item per **row**. The `type` column says what it is:

| `type` | Kind | Example | Has self-written text? | Used? |
|---|---|---|---|---|
| 1 | **story** | Link to an article, or "Ask HN: …", "Show HN: …" | Only for self-posts (`text` not empty) | ✅ secondary |
| 2 | **comment** | Opinion, reply | ✅ always | ✅ **main** |
| 3 | poll | Poll | Rarely | ❌ |
| 4 | pollopt | One poll option | Very short | ❌ |
| 5 | job | Job posting | Yes | ❌ (optional) |

According to the dataset page: about **49.4M items**, of which **43.1M comments** (≈ 87%) and **6.3M stories** (≈ 13%); 12.4 GB of Parquet in total.

#### Discussion trees — the hardest part to picture
A comment does **not** store which story it belongs to. It only stores `parent` = the item **directly above** it (a story or another comment):

```
story  id=1  "Y Combinator"            (type=1, parent=0, descendants=15)
 ├── comment id=15  (parent=1)          ← direct reply to the story
 │    └── comment id=17  (parent=15)    ← reply to comment 15
 │         └── ...
 └── comment id=...  (parent=1)
```

- `kids` = ids of the **direct replies** to the item.
- `descendants` = **total number of comments** in the whole tree below (meaningful for stories only).
- **Big-data consequence:** to know which **root story** a deep comment belongs to (to classify Ask HN / Show HN / link story), we must **join repeatedly** on `parent` until we reach `type = 1`. On 43M comments this is an expensive Spark operation — **a good candidate for experiment E2**.

#### Columns

| Column | Type | Meaning | Used for |
|---|---|---|---|
| `id` | integer | Unique item id | Primary key, joins |
| `type` | integer | 1 story, 2 comment, 3 poll, 4 pollopt, 5 job | Filter comments / stories |
| `by` | string | Author username | Aggregate statistics only (**never published**) |
| `time` | UTC timestamp | Creation time | **Monthly bucketing** — the main time axis |
| `text` | **HTML** string | Comment / self-post body | **Detector input** (after cleaning) |
| `title` | string | Story title (empty for comments) | Detect Ask HN / Show HN |
| `url` | string | External link of a story | Link story vs self-post |
| `score` | integer | Upvotes (stories) | Community reaction |
| `parent` | integer | Item directly above | Build trees, find root story |
| `kids` | list of integers | Direct replies | Number of replies |
| `descendants` | integer | Total comments in the tree | Story "heat" |
| `deleted` | 0/1 | 1 = deleted by author or moderator (most fields emptied) | **Drop** |
| `dead` | 0/1 | 1 = flagged or killed by moderators | **Drop** |
| `words` | list of strings | Pre-tokenised words, lower-cased, sorted alphabetically | Fast word counts (≥ 50 words filter) |
| `poll`, `parts` | int / list | Poll links | Not used |

> ⚠️ Comment scores are not exposed by the public API, so use **number of replies (`kids`)** for comments and `score` for stories. Re-check the `score` column for comments after download.

#### What a story and a comment look like
The first two rows of the dataset (official example on the dataset page):

**Story**

| Column | Value |
|---|---|
| `id` | 1 |
| `type` | 1 |
| `by` | pg |
| `time` | 2006-10-09 18:21:51 UTC |
| `title` | Y Combinator |
| `url` | http://ycombinator.com |
| `text` | *(empty — a link story)* |
| `score` | 57 |
| `parent` | 0 |
| `descendants` | 15 |

**Comment**

| Column | Value |
|---|---|
| `id` | 15 |
| `type` | 2 |
| `by` | sama |
| `time` | 2006-10-09 19:51:01 UTC |
| `text` | `&#34;the rising star of venture capital&#34; -unknown VC eating lunch on SHR` |
| `parent` | 1 *(the story above)* |
| `kids` | [17] |
| `title`, `url` | *(empty)* |

#### Why `text` must be cleaned
`text` is **raw HTML**, not plain text:
- Escaped characters: `&#34;` = `"`, `&#x27;` = `'`, `&gt;` = `>`.
- Tags: `<p>` (paragraph), `<a href=…>` (link), `<i>` (italic), `<pre><code>` (code).
- HN users **quote others with lines starting with `>`** (`&gt;` in HTML). Quoted text is **not written by the commenter** and must be removed before scoring.

Before / after cleaning (illustration):

```
Before: <p>&gt; AI will replace programmers<p>I don&#x27;t think so. In my
        experience <a href="https://...">this study</a> shows ...
After:  I don't think so. In my experience this study shows ...
```

#### Self-posts: Ask HN / Show HN
- **Ask HN:** `title` starts with `Ask HN:`, usually has `text`, no `url`.
- **Show HN:** `title` starts with `Show HN:`, presents a product/project; may have both `url` and `text`.
- **Link story:** has `url`, empty `text` → **cannot be measured** (content is on an external page).

#### Summary: keep vs drop

| Keep | Drop |
|---|---|
| `type = 2` (comments) — main part | `deleted = 1`, `dead = 1` |
| `type = 1` with non-empty `text` — secondary | Link stories (empty `text`) |
| Texts ≥ 50 words after cleaning | Polls, poll options, jobs |
| 2019 → 2026 | Quoted `>` lines, code blocks, URLs |

#### Reading the data with Spark (starter)

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("hn-explore").getOrCreate()

# one file per month: data/YYYY/YYYY-MM.parquet
hn = spark.read.parquet("s3a://<bucket>/hacker-news/raw/data/20{19,20,21,22,23,24,25,26}/*.parquet")

comments = (hn
    .filter((F.col("type") == 2) & (F.col("deleted") != 1) & (F.col("dead") != 1))
    .withColumn("month", F.date_format("time", "yyyy-MM"))
    .withColumn("n_words", F.size("words")))

# number of comments and average length per month
(comments.groupBy("month")
    .agg(F.count("*").alias("n"), F.avg("n_words").alias("avg_words"))
    .orderBy("month").show(100))
```

---

### 3.2 RAID — the data we train the detector on

- **Link:** https://huggingface.co/datasets/liamdugan/raid · `pip install raid-bench`
- **Meaning:** the most diverse **labelled** collection of human vs machine text available. The detector learns to tell the two apart on this data.
- **Used in:** the RAID paper (B1). The Wikipedia (A2) and Reddit (A1) papers do **not** train on RAID — they use zero-shot detectors.

| Property | Value |
|---|---|
| Domains (train/test) | news, books, abstracts, reviews, **reddit**, recipes, wiki, poetry |
| Extra domains | code, Czech, German |
| Generators (11) | chatgpt, gpt4, gpt3, gpt2, llama-chat, mistral, mistral-chat, mpt, mpt-chat, cohere, cohere-chat |
| Adversarial attacks (11) | homoglyph, number, article_deletion, insert_paragraphs, perplexity_misspelling, upper_lower, whitespace, zero_width_space, synonym, paraphrase, alternative_spelling |
| Decoding | greedy or sampling, with/without repetition penalty |
| Size | train ≈ 11.8 GB (incl. attacked copies) · test ≈ 1.22 GB · extra ≈ 3.71 GB |
| License | MIT |

**Columns:** `id`, `adv_source_id`, `source_id`, `model`, `decoding`, `repetition_penalty`, `attack`, `domain`, `title`, `prompt`, `generation`.
→ `generation` is the text; `model` says who wrote it — **this is the label** (`human` vs a generator).

**How we use it:**
- RAID's **test split has no public labels** (leaderboard only) → we **split the train set** into train/validation (by `source_id`).
- Closest domains: **reddit** (similar to HN comments) and **abstracts** (similar to arXiv).
- We keep only `attack = none`, 6 domains and 30–1000 words (rules R1–R8 in `scripts/raid/01_prepare_raid.py`).

---

### 3.3 Self-made HN test set — the data we calibrate on

- **Meaning:** the detector is trained on RAID but applied to HN — a **different writing style**. This set tells us how the detector behaves **on real HN comments**. This is what the Reddit paper (A1) lacks.
- **How we build it:**
  1. **Human part:** about 5,000 random HN comments from **2019–2021** (before ChatGPT, so human-written).
  2. **AI part:** for about 5,000 other comments from the same period, 2–3 open instruct LLMs (7–8B):
     - (a) **write a new** reply to the same parent/story;
     - (b) **only polish** the original comment.
- **What we measure:**
  - **FPR** on the human part → choose the threshold so that FPR = 1%.
  - **TPR** on the AI part, separately for modes (a) and (b).
- **Columns:** see `docs/data_dictionary.md` (section 3).

---

### 3.4 arXiv metadata — optional extension

- **Link:** https://www.kaggle.com/datasets/Cornell-University/arxiv · Hugging Face mirror: https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot (≈ 2.5M papers, CC0, synced weekly)
- **Used in:** Liang et al. (A3) use arXiv; *LLM-Generated or Human-Written? Comparing Review and Non-Review Papers on ArXiv* (2026) uses this exact Kaggle snapshot.
- **Meaning:** arXiv already has published estimates → if our pipeline reproduces the trend, **the method is more credible** when applied to HN.
- **Main columns:** `id`, `title`, `abstract`, `categories`, `versions`, `update_date`, `authors`, `doi`, …
- ⚠️ **Date trap:** `update_date` is the **last update**, not the submission date. Take the submission date from the **first entry of `versions`**.

---

## 4. Research gap (updated)

Related work found while reviewing the literature:

| Study | What it did | How it differs from this project |
|---|---|---|
| La Cava et al. (2025) — Reddit | Measured AI-text share on Reddit 2022–2024, compared engagement | Different platform; no validation set on Reddit; one detector, one threshold |
| "That's AI Slop, You Bot!" (2026) | Used HN + Reddit comments 2023–2026 | Studies **accusations of AI use**, not prevalence |
| lcamtuf blog | Checked front-page linked articles with a commercial detector | External articles, not comments; not academic |

**Gap statement:**
> No study has **systematically** measured the share of AI-generated text in **Hacker News comments and self-posts**. This project follows a design similar to the Reddit study (La Cava et al., 2025) and adds (1) a validation set from the HN domain itself, (2) threshold calibration, (3) confidence intervals, and (4) a system-performance evaluation on Spark/AWS.

---

## 5. Sources

**Datasets**
- Hacker News — https://huggingface.co/datasets/open-index/hacker-news
- Official HN API documentation (field meanings) — https://github.com/HackerNews/API
- RAID — https://huggingface.co/datasets/liamdugan/raid · https://github.com/liamdugan/raid
- arXiv — https://www.kaggle.com/datasets/Cornell-University/arxiv

**Papers**
- La Cava et al., 2025 — https://arxiv.org/abs/2510.07226
- Brooks et al., 2024 — https://arxiv.org/abs/2410.08044
- Liang et al., 2024 — https://arxiv.org/abs/2404.01268
- Liang et al., 2025 — https://arxiv.org/abs/2502.09747
- "That's AI Slop, You Bot!", 2026 — https://arxiv.org/abs/2606.12073
- Dugan et al., 2024 (RAID) — https://aclanthology.org/2024.acl-long.674
- Hans et al., 2024 (Binoculars) — https://proceedings.mlr.press/v235/hans24a.html
- Bao et al., 2024 (Fast-DetectGPT) — https://arxiv.org/abs/2310.05130
- Mitchell et al., 2023 (DetectGPT) — https://arxiv.org/abs/2301.11305
- Liang et al., 2023 (detector bias) — https://arxiv.org/abs/2304.02819
- LLM-Generated or Human-Written? Comparing Review and Non-Review Papers on ArXiv, 2026 — https://arxiv.org/abs/2601.17036
