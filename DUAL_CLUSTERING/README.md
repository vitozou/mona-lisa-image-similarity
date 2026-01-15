# M4: Dual Clustering Pipeline

**Parallel image + text pipelines with cluster-level intersection**

## Overview

The M4 Dual Clustering pipeline is the highest-precision approach to multimodal coordination detection. Unlike M1-M3 which fuse at the embedding or score level, M4 runs **two complete, parallel pipelines** (image + text) and then **intersects their clustering results**.

Users are only flagged as coordinated if they appear in clusters from **BOTH** modalities (in strict mode).

## Key Innovation

```
IMAGE PIPELINE                    TEXT PIPELINE
├── CLIP ViT-L/14                ├── BERTweet/TwHIN-BERT
├── FAISS Index                  ├── FAISS Index
├── User Graph                   ├── User Graph
└── Leiden Clustering            └── Leiden Clustering
        ↓                               ↓
    IMAGE_CLUSTERS                TEXT_CLUSTERS
        └───────────────┬──────────────┘
                        ↓
                INTERSECTION LOGIC
                (Strict AND / Relaxed OR / Weighted)
                        ↓
                FINAL COORDINATED GROUPS
```

**Cluster-Level Fusion:** Results are combined AFTER each modality completes its full pipeline.

## Architecture Comparison

| Aspect | M1 (Early) | M2 (Late) | M3 (Cross) | M4 (Dual) |
|--------|-----------|----------|-----------|-----------|
| Fusion point | Before FAISS | After FAISS | Unified space | **After clustering** |
| Architecture | 1 pipeline | 1 pipeline | 1 pipeline | **2 parallel pipelines** |
| Image encoder | CLIP | CLIP | CLIP | CLIP |
| Text encoder | BERTweet | BERTweet | CLIP | BERTweet |
| Precision | Medium | Medium | Medium | **Highest** |
| Recall | High | High | High | Lower (strict mode) |
| Complexity | Medium | Low | Medium | **Highest** |

## Pipeline Steps

1. **Run Image Pipeline** - Full Co-Image: encode → FAISS → graph → cluster
2. **Run Text Pipeline** - Parallel text pipeline: encode → FAISS → graph → cluster
3. **Match Clusters** - Find corresponding clusters by user overlap
4. **Apply Intersection Rule** - AND/OR/Weighted combination
5. **Output Final Clusters** - Users confirmed by both modalities

## Installation

```bash
# From project root
pip install -r DUAL_CLUSTERING/requirements.txt
```

### Dependencies

- All dependencies from `EARLY_FUSION/requirements.txt`
- `scipy` (optional, for optimal cluster matching)

## Usage

### Basic Usage

```bash
python -m DUAL_CLUSTERING.runner \
  --input input_data/tweets.parquet \
  --output output/DUAL_CLUSTERING/
```

### With Custom Config

```bash
python -m DUAL_CLUSTERING.runner \
  --input input_data/tweets.parquet \
  --output output/DUAL_CLUSTERING/ \
  --config DUAL_CLUSTERING/config/custom.yaml
```

### Regenerate All Outputs

```bash
python -m DUAL_CLUSTERING.runner \
  --input input_data/tweets.parquet \
  --output output/DUAL_CLUSTERING/ \
  --no-skip
```

## Input Format

CSV or Parquet file with columns:
- `post_id` - Unique identifier for each post
- `user_id` - User identifier
- `image_path` - Path to image file
- `text` - Post text content
- `timestamp_utc` (optional) - Timestamp for time window filtering

## Output Structure

```
output/DUAL_CLUSTERING/
├── image_pipeline/
│   ├── embeddings/
│   │   ├── image_embeddings.npy
│   │   └── image_metadata.parquet
│   ├── similarity/
│   │   └── pairs.parquet
│   ├── graphs/
│   │   └── edges.parquet
│   └── clusters/
│       └── image_clusters.parquet
│
├── text_pipeline/
│   ├── embeddings/
│   │   ├── text_embeddings.npy
│   │   └── text_metadata.parquet
│   ├── similarity/
│   │   └── pairs.parquet
│   ├── graphs/
│   │   └── edges.parquet
│   └── clusters/
│       └── text_clusters.parquet
│
└── intersection/
    ├── matched_clusters.parquet        # Image↔Text cluster pairs
    ├── intersection_evidence.parquet   # Which modality flagged each user
    ├── final_clusters.parquet          # Final user→cluster assignments
    └── cluster_summary.parquet         # Statistics per cluster
```

## Intersection Rules

M4's core innovation is the intersection logic applied to cluster results:

### Strict AND (Default)
```yaml
intersection:
  rule: strict_and
```
- **Highest precision**: User must be in BOTH image AND text clusters
- Best for: High-confidence detection, when false positives are costly
- Trade-off: May miss users coordinating in only one modality

### Relaxed OR
```yaml
intersection:
  rule: relaxed_or
```
- **Higher recall**: User in EITHER image OR text cluster is included
- Best for: Comprehensive detection, catching single-modality coordination
- Trade-off: More false positives

### Weighted
```yaml
intersection:
  rule: weighted
  weight_image: 0.5  # 50% image, 50% text
```
- **Balanced**: Weighted combination of cluster membership scores
- Best for: Tuning precision/recall balance
- Trade-off: Requires threshold tuning

## Configuration

### Default Configuration (`config/default.yaml`)

```yaml
pipeline: m4_dual_clustering
name: "M4 Dual Clustering"

# Image Pipeline
image_pipeline:
  embeddings:
    encoder: clip
    model_name: ViT-L/14
    batch_size: 32
  similarity_search:
    threshold: 0.85
    top_k: 50
    time_window_hours: 48
  clustering:
    algorithm: leiden
    resolution: 1.0

# Text Pipeline
text_pipeline:
  embeddings:
    encoder: bertweet
    model_name: vinai/bertweet-base
    batch_size: 64
  similarity_search:
    threshold: 0.80
    top_k: 50
    time_window_hours: 48
  clustering:
    algorithm: leiden
    resolution: 1.0

# Intersection (M4 specific)
intersection:
  rule: strict_and
  overlap_threshold: 0.5
  overlap_metric: jaccard
  min_cluster_size: 3
```

### Key Configuration Options

#### Intersection Rules
- `strict_and` - User must be in BOTH clusters (highest precision)
- `relaxed_or` - User in EITHER cluster (higher recall)
- `weighted` - Weighted combination with configurable weights

#### Overlap Settings
- `overlap_threshold` - Minimum user overlap to match clusters (0.0-1.0)
- `overlap_metric` - Similarity metric: `jaccard`, `overlap_coef`, `dice`

#### Per-Modality Tuning
- Different thresholds for image (0.85) vs text (0.80) pipelines
- Independent clustering resolution parameters

## Ablation Experiments

Run ablations with different configurations:

```bash
# Strict AND (highest precision)
python -m DUAL_CLUSTERING.runner \
  --config DUAL_CLUSTERING/config/ablations.yaml \
  --experiment m4_strict_and

# High recall configuration
python -m DUAL_CLUSTERING.runner \
  --config DUAL_CLUSTERING/config/ablations.yaml \
  --experiment m4_high_recall

# Balanced weighted approach
python -m DUAL_CLUSTERING.runner \
  --config DUAL_CLUSTERING/config/ablations.yaml \
  --experiment m4_balanced
```

### Available Experiments

See `config/ablations.yaml` for full list:

**Intersection Rules:**
- `m4_strict_and` - Strict AND (default)
- `m4_relaxed_or` - Relaxed OR
- `m4_weighted_balanced` - 50/50 weighted
- `m4_weighted_image_heavy` - 70/30 image bias
- `m4_weighted_text_heavy` - 30/70 text bias

**Overlap Thresholds:**
- `m4_overlap_30` through `m4_overlap_90`

**Combined Experiments:**
- `m4_high_precision` - Strict AND + high thresholds
- `m4_high_recall` - Relaxed OR + low thresholds
- `m4_balanced` - Weighted with moderate settings

## Understanding the Evidence Column

The `intersection_evidence.parquet` output includes an `evidence` column:

- **`both_modalities`**: User flagged by BOTH image AND text pipelines
- **`image_only`**: User only in image clusters (only in relaxed_or/weighted modes)
- **`text_only`**: User only in text clusters (only in relaxed_or/weighted modes)

This helps understand why each user was flagged and from which modality.

## When to Use M4

**Choose M4 when you need:**
- **Highest confidence** in coordination detection
- **Multi-modal confirmation** - users must be coordinated in both images AND text
- **Defensible results** - "This group was flagged because BOTH their images AND text show coordination patterns"
- **Research validation** - proving coordination is truly multi-modal

**Consider other pipelines when:**
- Single-modality coordination is acceptable (use M1 or M2)
- Cross-modal detection is needed (use M3)
- Computational resources are limited (M4 requires 2x compute)

## Python API

```python
from DUAL_CLUSTERING.intersection.cluster_matcher import ClusterMatcher
from DUAL_CLUSTERING.intersection.intersection_rules import IntersectionRules

# Load pre-computed clusters
image_clusters = pd.read_parquet('image_pipeline/clusters/image_clusters.parquet')
text_clusters = pd.read_parquet('text_pipeline/clusters/text_clusters.parquet')

# Match clusters between modalities
matcher = ClusterMatcher(overlap_threshold=0.5)
matched = matcher.match_clusters(image_clusters, text_clusters)

# Apply intersection rule
rules = IntersectionRules(rule='strict_and')
result = rules.apply(image_clusters, text_clusters)

# Create final clusters
final = rules.create_final_clusters(result, image_clusters, text_clusters)

# Analyze evidence
print(result['evidence'].value_counts())
```

## Directory Structure

```
DUAL_CLUSTERING/
├── README.md                        # This file
├── runner.py                        # Main pipeline orchestrator
├── requirements.txt                 # Dependencies
├── __init__.py
│
├── config/
│   ├── default.yaml                 # Default configuration
│   └── ablations.yaml               # Ablation experiments
│
├── image_pipeline/                  # Reuses CO-IMAGE components
│   └── __init__.py
│
├── text_pipeline/                   # Reuses EARLY_FUSION components
│   └── __init__.py
│
├── intersection/                    # M4's unique components
│   ├── __init__.py
│   ├── cluster_matcher.py           # Match clusters by user overlap
│   └── intersection_rules.py        # AND/OR/Weighted logic
│
└── graphs/                          # Placeholder (reuses CO-IMAGE)
    └── __init__.py
```

## References

- [Leiden Algorithm](https://www.nature.com/articles/s41598-019-41695-z)
- [Co-Image Pipeline](../CO-IMAGE/README.md)
- [EARLY_FUSION Pipeline](../EARLY_FUSION/README.md)
