# M2: Late Fusion Pipeline (Multimodal)

> **Multimodal coordination detection using score-level combination of image and text similarity**

---

## Overview

This pipeline combines image and text modalities at the **score level** rather than the embedding level. It runs two independent similarity searches (image and text), then combines the similarity scores using various fusion methods. This "late fusion" approach is the **easiest to implement** and naturally handles missing modalities.

**Key Difference from Early Fusion (M1):** Instead of concatenating embeddings before FAISS, Late Fusion runs two separate FAISS searches and combines scores afterward.

---

## Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  LAYER 1: IMAGE EMBEDDINGS                    │
│  (Reuse from Co-Image)                                       │
│  Images → CLIP ViT-L/14 → 768-dim vectors                    │
│  Output: embeddings/image/                                   │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                  LAYER 2: TEXT EMBEDDINGS                     │
│  (Reuse from EARLY_FUSION)                                   │
│  Text → Preprocessing → BERTweet → 768-dim vectors           │
│  Output: embeddings/text/                                    │
└───────────────────────────────┬──────────────────────────────┘
                                │
          ┌─────────────────────┴─────────────────────┐
          │                                           │
          ▼                                           ▼
┌─────────────────────────┐             ┌─────────────────────────┐
│  LAYER 3A: IMAGE FAISS  │             │  LAYER 3B: TEXT FAISS   │
│  Image embeddings       │             │  Text embeddings        │
│  → FAISS search         │             │  → FAISS search         │
│  → image_pairs.parquet  │             │  → text_pairs.parquet   │
│  Threshold: 0.85        │             │  Threshold: 0.80        │
└───────────────┬─────────┘             └───────────────┬─────────┘
                │                                       │
                └─────────────────┬─────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────┐
│                    LAYER 4: LATE FUSION                       │
│  Combine scores: α×sim_img + (1-α)×sim_text                  │
│  Methods: weighted_avg, max, geometric, harmonic             │
│  Output: fused_pairs.parquet                                 │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 5: GRAPH CONSTRUCTION                   │
│  (Reuse from Co-Image)                                       │
│  Fused pairs → User-user edges                               │
│  Output: graphs/                                             │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                    LAYER 6: CLUSTERING                        │
│  (Reuse from Co-Image)                                       │
│  User graph → Leiden community detection                     │
│  Output: clusters/                                           │
└──────────────────────────────────────────────────────────────┘
```

---

## Fusion Methods

| Method | Formula | Best For |
|--------|---------|----------|
| **Weighted Avg** | `α × sim_img + (1-α) × sim_text` | General use, tunable |
| **Max** | `max(sim_img, sim_text)` | Catch coordination in EITHER modality |
| **Geometric Mean** | `√(sim_img × sim_text)` | Require coordination in BOTH modalities |
| **Harmonic Mean** | `2×sim_img×sim_text / (sim_img + sim_text)` | Penalize low scores in either modality |

---

## Components to Compare (Ablations)

### Layer 2: Text Embeddings

| Component | Options | Description |
|-----------|---------|-------------|
| **Text Encoder** | BERTweet, TwHIN-BERT, Sentence-BERT | Social media text encoders |

### Layers 3A/3B: Similarity Search

| Component | Options | Description |
|-----------|---------|-------------|
| **Image Threshold** | 0.80, 0.85, 0.90, 0.95 | Minimum image similarity |
| **Text Threshold** | 0.70, 0.80, 0.85, 0.90 | Minimum text similarity |
| **Time Window** | 6h, 24h, 48h, 7d, None | Post time window filter |

### Layer 4: Late Fusion

| Component | Options | Description |
|-----------|---------|-------------|
| **Fusion Method** | weighted_avg, max, geometric, harmonic | Score combination strategy |
| **Alpha (α)** | 0.3, 0.5, 0.7 | Weight for image similarity |

---

## Directory Structure

```
LATE_FUSION/
├── README.md                        # This file
├── runner.py                        # Main pipeline orchestrator
├── requirements.txt                 # Dependencies
├── __init__.py
│
├── config/
│   ├── default.yaml                 # Default configuration
│   └── ablations.yaml               # Ablation experiments
│
├── fusion/
│   ├── __init__.py
│   ├── cli.py                       # Fusion CLI
│   └── score_combiner.py            # Late fusion score combination
│
├── similarity_search/               # Placeholder (reuses CO-IMAGE)
├── graphs/                          # Placeholder (reuses CO-IMAGE)
└── clustering/                      # Placeholder (reuses CO-IMAGE)
```

**Note:** Text encoding imports from EARLY_FUSION (no duplication):
```python
from EARLY_FUSION.embeddings.text.encoder import BERTweetEncoder
from EARLY_FUSION.embeddings.text.preprocessor import TweetPreprocessor
```

---

## Usage

### Full Pipeline

```bash
python -m LATE_FUSION.runner \
  --input input_data/tweets.csv \
  --output output/LATE_FUSION/ \
  --config LATE_FUSION/config/default.yaml
```

### Step-by-Step

#### Steps 1-2: Generate Embeddings

```bash
# These are run automatically by runner.py
# Image embeddings use CO-IMAGE CLIP
# Text embeddings use EARLY_FUSION BERTweet
```

#### Step 3A: Image Similarity Search

```bash
python -m CO_IMAGE.similarity_search.FAISS_FlatIP.cli \
  --embeddings-dir output/LATE_FUSION/embeddings/image \
  --output-dir output/LATE_FUSION/similarity/image \
  --threshold 0.85 \
  --save-image-edges
```

#### Step 3B: Text Similarity Search

```bash
python -m CO_IMAGE.similarity_search.FAISS_FlatIP.cli \
  --embeddings-dir output/LATE_FUSION/embeddings/text \
  --output-dir output/LATE_FUSION/similarity/text \
  --threshold 0.80 \
  --save-image-edges
```

#### Step 4: Late Fusion

```bash
python -m LATE_FUSION.fusion.cli \
  --image-pairs output/LATE_FUSION/similarity/image/image_pairs.parquet \
  --text-pairs output/LATE_FUSION/similarity/text/text_pairs.parquet \
  --output output/LATE_FUSION/similarity/fused \
  --fusion-method weighted_avg \
  --alpha 0.5
```

#### Steps 5-6: Graph + Clustering

```bash
# Graph Construction
python -m CO_IMAGE.graphs.cli \
  --pairs-dir output/LATE_FUSION/similarity/fused

# Clustering
python -m CO_IMAGE.clustering.cli \
  --edges-dir output/LATE_FUSION/graphs
```

---

## Input Data Format

Same as EARLY_FUSION - extends Co-Image format with `text` column:

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | string | Unique identifier for the account |
| `post_id` | string | Unique identifier for the post |
| `image_path` | string | Path to the image file |
| `text` | string | Post text/caption |
| `timestamp_utc` | datetime | When the post was created |

---

## Comparison with Early Fusion (M1)

| Aspect | Early Fusion (M1) | Late Fusion (M2) |
|--------|-------------------|------------------|
| **Fusion point** | Before FAISS | After FAISS |
| **FAISS indexes** | 1 (fused embeddings) | 2 (image + text) |
| **Embedding dim** | 1536 → 768 (after PCA) | 768 each |
| **Missing modalities** | Zero vector or skip | Natural handling |
| **Interpretability** | Single fused score | See image & text contribution |
| **Complexity** | PCA, concatenation | Score combination only |

---

## Advantages of Late Fusion

1. **Easiest to implement** - Extends existing CO-IMAGE pipeline directly
2. **Natural missing modality handling** - If text is missing, use image score alone
3. **Interpretable** - See exactly how much each modality contributed
4. **Independent thresholds** - Different thresholds for image vs text
5. **No dimensionality reduction** - No PCA needed

---

## Expected Results

### Hypothesis

Late Fusion will:
- **Similar performance** to Early Fusion with less complexity
- **Better interpretability** - can analyze modality contributions
- **More flexible** - easy to tune image vs text importance

### What This Comparison Proves

If Late Fusion performs similarly to Early Fusion:
- Simpler approach is preferred
- Cross-modal interactions (from concatenation) may not be important

If Early Fusion significantly outperforms Late Fusion:
- Concatenated embeddings capture important cross-modal patterns
- Worth the additional complexity

---

## Ablation Experiments

### Experiment 1: Fusion Method Comparison

```bash
for METHOD in weighted_avg max geometric harmonic; do
  python -m LATE_FUSION.fusion.cli \
    --image-pairs output/similarity/image/pairs.parquet \
    --text-pairs output/similarity/text/pairs.parquet \
    --output output/fused_${METHOD}/ \
    --fusion-method $METHOD
done
```

### Experiment 2: Alpha Weight Sweep

```bash
for ALPHA in 0.3 0.5 0.7; do
  python -m LATE_FUSION.fusion.cli \
    --fusion-method weighted_avg \
    --alpha $ALPHA \
    --output output/fused_alpha_${ALPHA}/
done
```

### Experiment 3: Threshold Sweep

```bash
for IMG_THRESH in 0.80 0.85 0.90; do
  for TXT_THRESH in 0.70 0.80 0.85; do
    # Run with different thresholds
  done
done
```

---

## Dependencies

```
# Core (same as EARLY_FUSION)
torch>=1.9.0
transformers>=4.20.0
sentence-transformers>=2.2.0

# Text processing
emoji>=2.0.0
regex>=2022.0.0

# Data & ML
numpy>=1.21.0
pandas>=1.3.0
faiss-cpu>=1.7.0
pyyaml>=6.0

# From CO-IMAGE
open-clip-torch>=2.0.0
igraph>=0.10.0
leidenalg>=0.9.0
```

Install:
```bash
pip install -r requirements.txt
```

---

## Implementation Status

| Component | Status | Notes |
|-----------|--------|-------|
| fusion/score_combiner.py | Complete | All 4 fusion methods |
| fusion/cli.py | Complete | CLI for fusion step |
| config/default.yaml | Complete | Default configuration |
| config/ablations.yaml | Complete | Ablation experiments |
| runner.py | Complete | Full pipeline orchestration |
| README.md | Complete | Documentation |

---

## Related Documentation

- [Early Fusion Pipeline (M1)](../EARLY_FUSION/README.md) — Embedding-level fusion
- [Co-Image Pipeline](../CO-IMAGE/README.md) — Image-only baseline
- [Multimodal Pipelines Overview](../MULTIMODAL_PIPELINES_README.md) — All multimodal architectures
- [Main Project README](../README.md) — Research overview
