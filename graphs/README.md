# Co-Image — Phase 4: User Similarity Graph

<img width="480" alt="USC Viterbi Logo" src="https://github.com/user-attachments/assets/20a89972-af31-4212-b270-1fdf06be0c7e" />

---

> **Phase 4 turns media-level similarity matches into a defensible, weighted user–user coordination graph.**  
> Output: an edge list you can prune + cluster in Phase 5.

---

## Table of Contents

- [What is Phase 4?](#what-is-phase-4)
- [Inputs and Outputs](#inputs-and-outputs)
- [Core Idea](#core-idea)
- [Step-by-Step Pipeline](#step-by-step-pipeline)
- [Edge Features (What We Compute)](#edge-features-what-we-compute)
- [Conservative Rules (Reduce Coincidence)](#conservative-rules-reduce-coincidence)
- [Edge Weight Options](#edge-weight-options)
- [File Structure](#file-structure)
- [Usage](#usage)
- [Ablations for the Paper](#ablations-for-the-paper)
- [Schemas](#schemas)
- [Privacy Notes](#privacy-notes)

---

## What is Phase 4?

Phase 3 produces **media–media matches**:

> "media A is similar to media B (within a coordination time window)".

Phase 4 converts those matches into a **user–user graph**:

> "user U repeatedly posted similar media to user V around the same time".

**Nodes** = users  
**Edges** = evidence of coordination, derived from media similarity  
**Edge weights/features** = how strong / repeated / diverse the evidence is

---

## Inputs and Outputs

### ✅ Input (from Phase 3)
A Parquet file containing media-level similarity pairs, e.g.:

- `media_id_1`, `media_id_2`
- `user_id_1`, `user_id_2`
- `post_id_1`, `post_id_2`
- `timestamp_1`, `timestamp_2`
- `similarity` (cosine similarity)

**Location**: `output/similarity_search/FAISS_FlatIP/similarity_pairs.parquet`

### ✅ Output (Phase 4)
A Parquet edge list:

- `user_u`, `user_v` (undirected canonical pair)
- `weight`
- `match_count`
- `topm_mean`, `max_sim`, `mean_sim`
- `unique_posts_u`, `unique_posts_v`
- `unique_media_u`, `unique_media_v`
- timing stats: `min_dt_hours`, `median_dt_hours`, `active_span_hours`
- `first_ts`, `last_ts`

**Location**: `output/graphs/user_edges.parquet`

This becomes the input to **Phase 5 (Pruning + Clustering)**.

---

## Core Idea

1. Treat each media-pair match as a **coordination event** between two users.
2. **Aggregate** events by user pair `(u, v)` into robust features.
3. Apply **conservative rules** so edges represent meaningful, repeated evidence.
4. Produce a weighted edge list ready for pruning + community detection.

---

## Step-by-Step Pipeline

### Step 0 — Clean and canonicalize (make the data graph-ready)

- Drop invalid rows:
  - `media_id_1 == media_id_2` (self-pairs)
  - optionally `user_id_1 == user_id_2` (self-edges)
- Canonicalize to an undirected user edge key:
  - `u = min(user_id_1, user_id_2)`
  - `v = max(user_id_1, user_id_2)`
- Parse timestamps consistently (UTC recommended)
- Compute `dt_hours = |timestamp_1 - timestamp_2|`

### Step 1 — Aggregate media matches into user edges

Group by `(u, v)` and compute:

- evidence strength (`match_count`, `topm_mean`, `max_sim`)
- diversity (`unique_posts_u/v`, `unique_media_u/v`)
- timing (`min_dt_hours`, `median_dt_hours`, activity span)

### Step 2 — Apply conservative rules (reduce coincidence)

Examples (choose a default, then ablate later):

- `match_count >= 2` or `>= 3`
- `unique_posts_u >= 2 AND unique_posts_v >= 2`
- `topm_mean >= τ_user` (often stricter than the media-level threshold)

### Step 3 — Define edge weight (what clustering will "see")

Pick one weight function for the *main pipeline* and include alternatives as ablations.

---

## Edge Features (What We Compute)

**Evidence**
- `match_count`: number of matched media pairs between users
- `mean_sim`: mean similarity over all matches
- `max_sim`: strongest similarity (often noisy alone)
- `topm_mean`: mean of top *m* similarities (m=3 or 5; robust)

**Diversity / anti-coincidence**
- `unique_posts_u`, `unique_posts_v`
- `unique_media_u`, `unique_media_v`

**Timing**
- `min_dt_hours`, `median_dt_hours`
- `first_ts`, `last_ts`
- `active_span_hours`: time span from first to last match

---

## Conservative Rules (Reduce Coincidence)

Why this exists: one meme can connect thousands of users.

Common defensible rules:

- **Repeated evidence:** require `match_count >= r` (r=2 or 3)
- **Multi-post evidence:** require `unique_posts_u >= 2` and `unique_posts_v >= 2`
- **Quality gate:** require `topm_mean >= τ_user` (e.g., 0.85)

---

## Edge Weight Options

### Baseline 1 — Count
```text
weight = match_count
```
Simple, interpretable; can be inflated by popular content.

### Baseline 2 — Similarity only
```text
weight = topm_mean
```
Strong quality signal; can be overly influenced by a single strong match.

### Recommended default — Combined
```text
weight = topm_mean * log(1 + match_count)
```
Rewards repeated strong similarity without letting raw count dominate.

### Research-heavy option — Popularity-corrected (IDF-style)
Downweight images/templates that appear everywhere (future enhancement / ablation).

---

## File Structure

```
graphs/
├── __init__.py
├── builder.py          # GraphBuilder class
├── utils.py             # Utilities (canonicalization, feature computation)
├── cli.py               # CLI script
└── README.md            # This file
```

## Usage

### CLI Usage

```bash
python -m graphs.cli \
    --input output/similarity_search/FAISS_FlatIP/similarity_pairs.parquet \
    --output output/graphs/user_edges.parquet \
    --min-match-count 2 \
    --min-unique-posts 2 \
    --min-topm-mean 0.85 \
    --topm 3 \
    --weight-method combined \
    [--drop-self-edges]
```

**Arguments:**
- `--input`: Path to similarity_pairs.parquet from Phase 3
- `--output`: Output path for user edges (default: `output/graphs/user_edges.parquet`)
- `--min-match-count`: Minimum number of matches required (default: 2)
- `--min-unique-posts`: Minimum unique posts per user (default: 2)
- `--min-topm-mean`: Minimum topm_mean threshold (default: 0.85)
- `--topm`: Number of top similarities to average (default: 3)
- `--weight-method`: Edge weight method - `count`, `similarity`, or `combined` (default: `combined`)
- `--drop-self-edges`: Drop edges where user_id_1 == user_id_2

### Programmatic Usage

```python
from graphs.builder import GraphBuilder
import pandas as pd

# Read similarity pairs
pairs_df = pd.read_parquet("output/similarity_search/FAISS_FlatIP/similarity_pairs.parquet")

# Initialize builder
builder = GraphBuilder(
    min_match_count=2,
    min_unique_posts=2,
    min_topm_mean=0.85,
    topm=3,
    weight_method="combined"
)

# Build graph
edges_df = builder.build_graph(pairs_df)

# Save
edges_df.to_parquet("output/graphs/user_edges.parquet", index=False)
```

---

## Ablations for the Paper

Phase 4 has **graph-construction ablations** (analogous to CLIP vs DINO but at the graph layer):

### A) Edge weight ablation
Compare:
- `match_count`
- `topm_mean`
- `topm_mean * log(1 + match_count)`
- (optional) popularity-corrected weight

### B) Conservative rule ablation
Compare:
- no rules (>=1 match)
- `match_count >= 2`
- `match_count >= 3`
- `match_count >= 2` + `unique_posts_u/v >= 2`

### C) Sensitivity (hyperparameters)
Compare:
- similarity threshold `τ` (0.75 / 0.80 / 0.85)
- `top_k` from Phase 3 (25 / 50 / 100)
- `m` in `topm_mean` (3 vs 5)

### D) Null baselines (if no ground truth labels)
- time-shuffle timestamps
- user-shuffle media→user assignment  
Expected result: dense coordination structure collapses.

---

## Schemas

### Input: similarity_pairs (Phase 3)
Minimal required columns:

- `media_id_1`, `media_id_2`
- `user_id_1`, `user_id_2`
- `post_id_1`, `post_id_2` (recommended)
- `timestamp_1`, `timestamp_2`
- `similarity`

### Output: user_edges (Phase 4)
Recommended columns:

- `user_u`, `user_v` *(canonical, undirected)*
- `weight`
- `match_count`
- `mean_sim`, `max_sim`, `topm_mean`
- `unique_posts_u`, `unique_posts_v`
- `unique_media_u`, `unique_media_v`
- `min_dt_hours`, `median_dt_hours`, `active_span_hours`
- `first_ts`, `last_ts`

---

## Privacy Notes

For ICWSM-style submissions, avoid exposing raw user identifiers in shared artifacts.

Recommended practices:
- store `user_u` / `user_v` as **hashed IDs** in public releases
- keep a private mapping table (only inside the lab)
- when presenting examples, use **redacted screenshots** or anonymized handles

Phase 4 is compatible with both:
- **fully anonymized** pipelines (hashed IDs only), or
- internal lab pipelines (raw IDs kept behind access control)

---

✅ **Next:** Phase 5 will take `user_edges.parquet`, prune edges, and run community detection (Leiden/Louvain) to extract coordination clusters.



