# Co-Image – *Detect coordinated campaigns through image reuse*

<img src="https://github.com/user-attachments/assets/20a89972-af31-4212-b270-1fdf06be0c7e" alt="USC Viterbi Logo" width="480" />
<img src="https://github.com/user-attachments/assets/14eb92fc-8fa1-4e93-a55a-be75b955b768" alt="USC ISI Logo" width="170" />
<img src="https://github.com/user-attachments/assets/11092de4-fd8a-4664-bc02-cc3e102acf4e" alt="HUMANS Lab Logo" width="170" />

---

> **Coordinated campaigns often reuse the same visual assets across many accounts. Co-Image turns image reuse + timing into a user network, then clusters it to surface coordinated communities.**

---

## Table of Contents

* [What is Co-Image?](#what-is-co-image)
* [Why This Research Matters](#why-this-research-matters)
* [The Problem](#the-problem)
* [The Core Idea](#the-core-idea)
* [🚀 Project Plan / Milestones](#-project-plan--milestones)
* [🧱 System Architecture (High Level)](#-system-architecture-high-level)
* [🔬 Pipeline Steps (Detailed)](#-pipeline-steps-detailed)
* [📈 Outputs & Evaluation](#-outputs--evaluation)
* [🌎 Example Impact Scenario (Political Coordination)](#-example-impact-scenario-political-coordination)
* [🛠️ Tech Stack (Suggested)](#-tech-stack-suggested)
* [✍️ Paper Plan (What We’ll Write)](#️-paper-plan-what-well-write)
* [About](#about)

---

## What is Co-Image?

**Co-Image** is an end-to-end pipeline that:

1. **Collects images** posted by many users (starting with Twitter/X image URLs + timestamps)
2. Converts each image into an **embedding** (vector representation)
3. Finds **similar image pairs** efficiently (cosine similarity; ANN search such as FAISS/HNSW)
4. Builds a **user–user similarity network**:
   * **nodes = users**
   * **edges = repeated/high-confidence image similarity within a short time window**
5. **Clusters** this user graph to surface **dense communities** with unusually high shared image similarity

Key point: this pipeline surfaces **coordinated-looking communities** (shared assets / synchronized dissemination). It **does not** by itself prove “same person,” “same organization,” or intent—those require additional signals and/or investigation.

---

## Why This Research Matters

This is not “just cosine similarity.”

The research value is that we’re building a **scalable and reproducible instrument** to detect a coordination signal based on:

* **Multimedia reuse** (near-duplicate images across accounts)
* **Temporal alignment** (posted within a short time interval)
* **Network structure** (dense user clusters)

Impact:

* **Systematic detection at scale:** Similarity search is easy on small data, but reliable coordination discovery requires robust ingestion, efficient retrieval, conservative linking rules, and graph pruning to reduce false positives.
* **Reusable for future studies:** Once the pipeline exists, the lab can run it on new datasets or time periods with minimal rework.
* **Supports investigation & measurement:** The output clusters provide high-quality candidates for manual review, labeling, and follow-up analyses (e.g., link sharing, text reuse, or AI-generated media prevalence).

---

## The Problem

If you want to identify coordinated campaigns, you can’t just “look at accounts one by one.”
Coordination often shows up as:

* **Repeated reuse of the same (or near-duplicate) visual assets**
* **Posts occurring close in time**
* **Multiple accounts amplifying the same narrative**

But checking “every image against every image” is too expensive, and organic sharing (memes/news) creates lots of noise.

---

## The Core Idea

**Turn image reuse into a network.**

* Image similarity → evidence
* Evidence aggregated per user-pair → edge weight
* User graph → clustered into communities

We also use a **time-based sliding window** (max interval ~2 days) so we only compare posts that could plausibly be coordinated (and to reduce compute).

---

## 🚀 Project Plan / Milestones

### Workstreams (Baseline + Ablations)
- **Bryan (baseline):** **CLIP + FAISS** for scalable image/video similarity.
- **Vito (ablation track):** **DINOv2 + HNSW** to test robustness vs the CLIP baseline.
- **Paper-facing goal:** run ablations to justify design choices with evidence:
  - **Encoder ablation:** CLIP vs DINOv2
  - **ANN ablation:** FAISS Flat vs FAISS IVF vs HNSW



### Phase 0 — Repo + Setup
- [ ] Create repo structure, environment, configs
- [ ] Define dataset schema (posts + images + timestamps)

### Phase 1 — Fix Twitter/X Image Ingestion (Blocker)
- [ ] Fix/restore scraper so it **downloads images again**
- [ ] Store: `user_id`, `post_id`, `timestamp`, `image_url`, `local_path`

### Phase 2 — Embeddings
- [ ] Implement **image embeddings**
  - **Baseline (Bryan):** CLIP-style encoder → image vectors
  - **Ablation (Vito):** DINOv2 encoder → image vectors
- [ ] Implement **video embeddings** (v1)
  - Sample frames/keyframes → embed frames (CLIP) → pool to a single video vector
- [ ] Batch embed all media → **persist vectors** + metadata mapping

### Phase 3 — Similarity Search (ANN)
- [ ] **Baseline:** FAISS index for top-k nearest neighbors
- [ ] **Ablation:** compare FAISS **Flat vs IVF vs HNSW**
- [ ] Enforce **2-day sliding window** to reduce compute + focus on likely coordination
- [ ] Retrieve top-k neighbors per media item → keep above similarity threshold

### Phase 4 — Build User Similarity Graph
- [ ] Convert image matches into user-user edges
- [ ] Aggregate multiple matches (count / avg / top-k avg)
- [ ] Add conservative rules (e.g., require repeated matches to reduce coincidence)

### Phase 5 — Pruning + Clustering
- [ ] Edge thresholding (drop weak edges)
- [ ] Optional centrality pruning to reduce false positives
- [ ] Community detection (Leiden/Louvain) to extract clusters

---

### Post-Pipeline: Research Paper Preparation

> **Note:** Phases 6-7 are **not part of the core pipeline**. They are optional post-processing steps for producing research paper outputs. The pipeline is complete after Phase 5 (Clustering).

### Phase 6 — Analysis + Reporting *(Post-Pipeline)*
Jupyter notebooks and scripts for analyzing pipeline outputs:
- [ ] Cluster statistics: size distribution, density, edge weights
- [ ] Example visualizations: matched image pairs within clusters
- [ ] Timing analysis: posting patterns within coordinated groups
- [ ] Optional: AI-generated image detection prevalence in clusters
- [ ] Ablation comparisons: FlatIP vs IVF vs HNSW recall/speed tradeoffs

**Typical outputs:** Tables, charts, and example figures for the paper.

### Phase 7 — Paper Writing + Release *(Post-Pipeline)*
Final paper preparation and reproducibility:
- [ ] Write methodology section (pipeline architecture, design choices)
- [ ] Write evaluation section (ablation results, cluster quality metrics)
- [ ] Produce publication-ready figures (network diagrams, cluster examples)
- [ ] Create reproducibility checklist and document limitations
- [ ] Prepare dataset release (if applicable)

---

## 🧱 System Architecture (High Level)

```text
┌──────────────────────────────────────────────────────────────┐
│                       DATA INGESTION                          │
│  • Twitter/X scraper + image downloader (fix needed)          │
│  • Metadata store: user_id, post_id, time, image_url/path     │
└───────────────────────────────┬──────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────┐
│                       EMBEDDING LAYER                          │
│  • **Images:** CLIP (baseline) + DINOv2 (ablation) → vectors  │
│  • **Videos (v1):** sample frames → CLIP → pooled vectors     │
│  • Persist vectors + mapping to media_id/user_id/time          │
└───────────────────────────────┬──────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────┐
│                 SIMILARITY SEARCH (ANN)                        │
│  • FAISS/HNSW index                                            │
│  • Query top-k neighbors per image                             │
│  • Filter by time window (≤ 2 days)                            │
└───────────────────────────────┬──────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────┐
│                    USER GRAPH CONSTRUCTION                     │
│  • Users = nodes                                               │
│  • Edge(u,v) = aggregated evidence of repeated similar images  │
└───────────────────────────────┬──────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────┐
│                  PRUNING + CLUSTER DETECTION                   │
│  • edge thresholding + optional centrality pruning             │
│  • community detection (Leiden/Louvain)                        │
└───────────────────────────────┬──────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────┐
│                         OUTPUTS                                │
│  • ranked clusters + example reused images                     │
│  • stats + evaluation + paper figures                          │
└──────────────────────────────────────────────────────────────┘
```

---

## 🔬 Pipeline Steps (Detailed)

### 1) Ingest posts + images
Minimum schema:

```json
{
  "post_id": "string",
  "user_id": "string",
  "timestamp_utc": "ISO-8601",
  "image_url": "string",
  "image_path": "string"
}
```

### 2) Convert media → embeddings

**Image workflow**
- Encode each image with **CLIP** (baseline) and **DINOv2** (ablation)
- Normalize vectors (for cosine similarity)

**Video workflow (v1)**
- Sample frames/keyframes (e.g., fixed FPS or N evenly spaced frames)
- Encode frames with **CLIP** → pool (mean/top-k mean) → one vector per video

**Storage (Phase 2 output):**
- **Location**: `output/embeddings/image/CLIP/`
- **Format**: Sharded `.npy` files (embeddings) + `.parquet` files (metadata)
- **Schema**:
  - Embeddings: float32 arrays, shape `(N, 768)` for CLIP ViT-L/14
  - Metadata: `media_id`, `user_id`, `post_id`, `timestamp_utc`, `image_path`, `shard_id`, `embedding_idx`
- **See**: `embeddings/image/CLIP/README.md` for detailed documentation

### 3) Find similar media (with time window)
For a media item at time *t*:
1. Query **FAISS** for top-k nearest neighbors (cosine / inner-product on normalized vectors)
2. Filter to candidates where `abs(t - t_neighbor) <= 2 days`
3. Keep matches above a similarity threshold

**Ablations**
- Encoders: CLIP vs DINOv2
- ANN indexes: FAISS Flat vs FAISS IVF vs HNSW


### 4) Turn image matches into user edges
For each matched image pair (A,B):
- u = user(A), v = user(B)
- update edge evidence (u,v)

Aggregation examples:
- `weight(u,v) = count(matches)`
- `weight(u,v) = average(similarity)`
- `weight(u,v) = top_k_average(similarity)`

### 5) Prune + cluster the graph
Common strategies:
- **Edge thresholding** (drop weak edges)
- **Node pruning via centrality** (keep highly connected nodes)
- **Edge filtering + node pruning** (stricter; precision-first)

Then run community detection to get clusters.

---

## 📈 Outputs & Evaluation

**Outputs**
- A set of clusters: `{cluster_id → list(user_ids)}`
- For each cluster:
  - representative reused images
  - timing distributions
  - edge density / degree stats
  - optional: AI-generated image prevalence

**Evaluation (practical + defensible)**
- Spot-check top clusters (human validation)
- Measure sensitivity to:
  - time window size (2 days vs smaller)
  - similarity threshold
  - edge aggregation rule
  - pruning strategy (recall vs precision tradeoff)

---


## 🔁 Ablation Plan (What We’ll Compare)

We will justify our design choices with controlled comparisons:

- **Encoder ablation (representation quality):**
  - **CLIP** vs **DINOv2** on the same media set
- **ANN ablation (retrieval/scalability):**
  - **FAISS Flat** vs **FAISS IVF** vs **HNSW** on the same embeddings

**Baseline vs comparison track**

- **Bryan:** CLIP + FAISS (baseline)
- **Vito:** DINOv2 + HNSW (comparison)

## 🌎 Example Impact Scenario (Political Coordination)

Imagine a coordinated campaign distributes the same poster/meme template to many accounts.

Accounts post these visuals in bursts to maximize reach. Even if the accounts look unrelated, repeated near-duplicate images posted within short intervals can reveal a coordinated dissemination network.

Co-Image would:
1. detect near-duplicate visuals across accounts,
2. link users who repeatedly share them within short time windows,
3. cluster the resulting user network into communities that likely represent coordinated amplification.

This supports election integrity and influence-operations research by turning “suspected coordination” into measurable, reproducible evidence.

---

## 📁 Project Structure

The project is organized to separate code, input data, and output data:

```
mona-lisa-image-similarity/
├── input_data/              # Input data (scraper outputs, test images)
├── output/                  # All pipeline outputs organized by phase
│   ├── embeddings/          # Phase 2: Embedding outputs
│   │   └── image/
│   │       └── CLIP/         # CLIP embeddings (.npy, .parquet files)
│   ├── similarity_search/    # Phase 3: Similarity search results
│   └── graphs/              # Phase 4-5: User graphs and clusters
├── embeddings/               # Phase 2: Embedding code
│   ├── image/
│   │   ├── CLIP/            # CLIP encoder implementation
│   │   └── DINOv2/          # DINOv2 encoder (ablation)
│   └── cli.py               # CLI for generating embeddings
├── similarity_search/        # Phase 3: Similarity search code
│   ├── FAISS_FlatIP/        # FAISS FlatIP (exact search baseline)
│   ├── FAISS_IVF/           # FAISS IVF (cluster-based ANN)
│   ├── FAISS_HNSW/          # FAISS HNSW (graph-based ANN)
│   └── common/              # Shared utilities (UserGraphBuilder)
└── README.md                # This file
```

### Output Organization

**Phase 2 - Embeddings:**
- **Location**: `output/embeddings/image/CLIP/`
- **Files**:
  - `embeddings_XXXX.npy`: Binary NumPy arrays with embedding vectors
  - `metadata_XXXX.parquet`: Metadata (user_id, post_id, timestamp, etc.)
  - `index.parquet`: Lookup table for fast embedding retrieval
- **Format**: Sharded by count (default: 10,000 embeddings per shard)

This structure keeps code separate from data and makes it easy to:
- Run multiple experiments with different datasets
- Clean outputs without affecting code
- Share outputs without sharing code
- Organize outputs by pipeline phase

---

## 🛠️ Tech Stack (Suggested)

### Python / ML
- Python 3.x
- PyTorch
- **CLIP / OpenCLIP** (baseline image + frame embeddings)
- **DINOv2** (ablation encoder)

### Similarity Search
- **FAISS** (baseline)
  - Index variants for ablation: **Flat**, **IVF**, **HNSW**


### Graph + Clustering
- networkx / igraph
- Leiden / Louvain community detection

### Data
- parquet/csv for metadata
- local disk or cloud object storage for images

---

## ✍️ Paper Plan (What We’ll Write)

**Research Question (example framing)**
“How effectively can time-bounded image similarity networks surface coordinated account communities in social media datasets?”

**Core contributions**
1. A reproducible, scalable pipeline for image-based coordination discovery
2. An empirical analysis of the clusters found (properties + examples)
3. An evaluation of design choices (time window, thresholds, pruning)

**Sections**
- Introduction + motivation (coordination/campaigns)
- Related work (similarity networks, CIB detection)
- Method (ingest → embeddings → ANN → graph → pruning → clustering)
- Experiments + evaluation
- Case studies (top clusters with qualitative inspection)
- Limitations (memes/news confounds; similarity ≠ same operator)
- Conclusion + future work (AI-generated cluster analysis)

---

## About

Co-Image is a HUMANS Lab pipeline project that detects coordinated-looking communities by converting image reuse + timing into a user similarity graph, then clustering that graph to surface coordinated amplification patterns.
