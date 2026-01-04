# Co-Image Pipeline

> **Detect coordinated campaigns through image reuse**

---

## Overview

Co-Image is the primary pipeline for detecting coordinated social media campaigns. It transforms image reuse patterns into a user similarity network, then clusters that network to surface coordinated communities.

**Key Insight:** Coordinated campaigns often reuse the same visual assets across many accounts within short time windows. Co-Image turns this signal into measurable network structure.

---

## Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     PHASE 1: EMBEDDINGS                       │
│  Images → CLIP/DINOv2 Encoder → Normalized Vectors           │
│  Output: embeddings/*.npy + metadata/*.parquet               │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 PHASE 2: SIMILARITY SEARCH                    │
│  Embeddings → FAISS Index → Top-k Neighbors per Image        │
│  Filter: similarity ≥ τ AND time_diff ≤ window               │
│  Output: match pairs with scores                             │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 PHASE 3: GRAPH CONSTRUCTION                   │
│  Image Matches → User-User Edges (aggregated evidence)       │
│  Edge weight = f(match_count, similarities)                  │
│  Output: user_graph.graphml                                  │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                    PHASE 4: CLUSTERING                        │
│  User Graph → Community Detection (Leiden/Louvain)           │
│  Output: clusters.json + cluster_stats.csv                   │
└──────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
Co-Image/
├── README.md                    # This file
├── input/                       # Input data
│   └── images/                  # Source images
├── output/                      # Pipeline outputs
│   ├── embeddings/              # Phase 1 outputs
│   ├── similarity/              # Phase 2 outputs
│   ├── graphs/                  # Phase 3 outputs
│   └── clusters/                # Phase 4 outputs
│
├── embeddings/                  # Phase 1: Embedding code
│   ├── cli.py                   # CLI entrypoint
│   ├── image/
│   │   ├── CLIP/                # CLIP encoder (baseline)
│   │   │   ├── encoder.py
│   │   │   └── shard_manager.py
│   │   ├── DINOv2/              # DINOv2 encoder (ablation C1)
│   │   │   └── encoder.py
│   │   └── utils.py
│   └── requirements.txt
│
├── similarity_search/           # Phase 2: Similarity search code
│   ├── FAISS_FlatIP/            # Exact search (baseline)
│   │   ├── cli.py
│   │   ├── indexer.py
│   │   └── utils.py
│   ├── FAISS_IVF/               # Cluster-based ANN (ablation C3)
│   │   ├── cli.py
│   │   ├── indexer.py
│   │   └── utils.py
│   ├── FAISS_HNSW/              # Graph-based ANN (ablation C3)
│   │   ├── cli.py
│   │   ├── indexer.py
│   │   └── utils.py
│   └── common/
│       └── graph_builder.py
│
├── graphs/                      # Phase 3: Graph construction code
│   ├── cli.py
│   ├── builder.py
│   └── utils.py
│
└── clustering/                  # Phase 4: Clustering code
    ├── cli.py
    ├── clusterer.py
    └── utils.py
```

---

## Phase Details

### Phase 1: Embeddings

Convert images into dense vector representations.

**Baseline:** CLIP ViT-L/14 (768-dimensional vectors)
**Ablation (C1):** DINOv2 ViT-L/14

```bash
# Generate CLIP embeddings
python -m embeddings.cli \
  --encoder clip \
  --input input/images/ \
  --output output/embeddings/clip/

# Generate DINOv2 embeddings (ablation)
python -m embeddings.cli \
  --encoder dinov2 \
  --input input/images/ \
  --output output/embeddings/dinov2/
```

**Output Format:**
- `embeddings_XXXX.npy`: Sharded embedding arrays
- `metadata_XXXX.parquet`: Metadata (user_id, post_id, timestamp, image_path)
- `index.parquet`: Lookup table for embedding retrieval

---

### Phase 2: Similarity Search

Find similar image pairs using approximate nearest neighbor search.

**Baseline:** FAISS FlatIP (exact search)
**Ablations (C3):** FAISS IVF, FAISS HNSW

**Configurable Parameters:**
- **Similarity Threshold (τ):** 0.80, 0.85, 0.90, 0.95 (ablation C4)
- **Time Window:** 6h, 24h, 2d, 7d, None (ablation C5)
- **Top-k:** Number of neighbors to retrieve per query

```bash
# Run similarity search with FlatIP (baseline)
python -m similarity_search.FAISS_FlatIP.cli \
  --embeddings output/embeddings/clip/ \
  --output output/similarity/ \
  --threshold 0.90 \
  --time-window 48h \
  --top-k 100

# Run with IVF (ablation)
python -m similarity_search.FAISS_IVF.cli \
  --embeddings output/embeddings/clip/ \
  --output output/similarity/ \
  --threshold 0.90 \
  --nlist 100 \
  --nprobe 10
```

**Output Format:**
- `matches.parquet`: Pairs (image_a, image_b, similarity, time_diff)

---

### Phase 3: Graph Construction

Convert image matches into user-user edges.

**Configurable Parameters:**
- **Edge Aggregation:** count, average, top_k_avg, max (ablation C6)
- **Minimum Matches:** 1, 2, 3 (ablation C7)

```bash
python -m graphs.cli \
  --matches output/similarity/matches.parquet \
  --output output/graphs/ \
  --aggregation count \
  --min-matches 2
```

**Output Format:**
- `user_graph.graphml`: NetworkX graph with weighted edges
- `edge_list.parquet`: Edge list with weights and evidence counts

---

### Phase 4: Clustering

Detect communities in the user graph.

**Baseline:** Leiden algorithm
**Ablations (C8):** Louvain, Label Propagation

**Configurable Parameters:**
- **Algorithm:** leiden, louvain, label_propagation (ablation C8)
- **Resolution:** 0.5 - 2.0 (ablation C9)

```bash
python -m clustering.cli \
  --graph output/graphs/user_graph.graphml \
  --output output/clusters/ \
  --algorithm leiden \
  --resolution 1.0
```

**Output Format:**
- `clusters.json`: Cluster assignments `{cluster_id: [user_ids]}`
- `cluster_stats.csv`: Statistics per cluster (size, density, avg_weight)

---

## Configuration Reference

### Default Configuration (Baseline)

| Parameter | Default Value | Phase |
|-----------|---------------|-------|
| Encoder | CLIP ViT-L/14 | 1 |
| ANN Index | FAISS FlatIP | 2 |
| Similarity Threshold (τ) | 0.90 | 2 |
| Time Window | 48 hours | 2 |
| Edge Aggregation | count | 3 |
| Minimum Matches | 2 | 3 |
| Clustering Algorithm | Leiden | 4 |
| Resolution | 1.0 | 4 |

### Ablation Parameters

See [Component-Level Ablations](../ablations/README.md) for all configurable options.

---

## Input Data Schema

Expected input format for posts/images:

```json
{
  "post_id": "string",
  "user_id": "string",
  "timestamp_utc": "ISO-8601",
  "image_url": "string",
  "image_path": "string (local path)"
}
```

Store as `input/posts.parquet` or `input/posts.csv`.

---

## Outputs & Evaluation

### Final Outputs

- **Clusters:** Sets of users with high image reuse similarity
- **Evidence:** Matched image pairs that link users within clusters
- **Statistics:** Cluster size distribution, density, edge weights

### Evaluation Approach

1. **Quantitative:** Modularity, cluster size distribution, edge density
2. **Qualitative:** Manual inspection of top clusters and matched images
3. **Ablation Comparison:** How do results change across parameter choices?

---

## Example Usage (Full Pipeline)

```bash
cd Co-Image

# Phase 1: Generate embeddings
python -m embeddings.cli \
  --encoder clip \
  --input input/images/ \
  --output output/embeddings/clip/

# Phase 2: Similarity search
python -m similarity_search.FAISS_FlatIP.cli \
  --embeddings output/embeddings/clip/ \
  --output output/similarity/ \
  --threshold 0.90 \
  --time-window 48h

# Phase 3: Build user graph
python -m graphs.cli \
  --matches output/similarity/matches.parquet \
  --output output/graphs/ \
  --aggregation count \
  --min-matches 2

# Phase 4: Cluster communities
python -m clustering.cli \
  --graph output/graphs/user_graph.graphml \
  --output output/clusters/ \
  --algorithm leiden \
  --resolution 1.0
```

---

## Related Documentation

- [Main Project README](../README.md) — Research overview and ablation study design
- [Pipeline Ablations](../pipelines/README.md) — Alternative architectures (P1-P4)
- [Component Ablations](../ablations/README.md) — Parameter sweeps (C1-C9)
- [Statistical Baselines](../ablations/baselines/) — Null models (B1-B2)
