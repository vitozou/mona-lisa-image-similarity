# M3: CLIP Cross-Modal Pipeline

**Multimodal coordination detection using CLIP's unified embedding space**

## Overview

The M3 CLIP Cross-Modal pipeline is a unique approach to multimodal coordination detection. Unlike M1 (Early Fusion) and M2 (Late Fusion) which use separate encoders for images and text, M3 uses **CLIP for both modalities**, placing them in the **same 768-dimensional embedding space**.

This uniquely enables **cross-modal similarity detection**: User A's image can match User B's text because both are represented in the same semantic space.

## Key Innovation

```
Images → CLIP Image Encoder ─┐
                             ├→ Unified FAISS Index (768-dim) → Graph → Clusters
Texts  → CLIP Text Encoder ──┘
              (same model!)
```

**Cross-Modal Matching:** An image of a protest can match text about "joining the march" because CLIP aligns images and text semantically.

## Architecture Comparison

| Aspect | M1 Early Fusion | M2 Late Fusion | M3 Cross-Modal |
|--------|-----------------|----------------|----------------|
| Image encoder | CLIP | CLIP | CLIP |
| Text encoder | BERTweet | BERTweet | **CLIP** |
| Embedding space | Separate → concat | Separate | **Unified** |
| Cross-modal matching | No | No | **Yes** |
| Within-modal threshold | 0.85 | 0.85/0.80 | 0.80 |
| Cross-modal threshold | N/A | N/A | **0.25** |

## Pipeline Steps

1. **Encode Images with CLIP** - Extract 768-dim image embeddings
2. **Encode Texts with CLIP** - Extract 768-dim text embeddings (same space!)
3. **Build Unified Index** - Single FAISS index with type tracking
4. **Find Similar Pairs** - With match type filtering (image↔image, text↔text, **image↔text**)
5. **Graph Construction** - Reuses CO-IMAGE components
6. **Clustering** - Reuses CO-IMAGE components

## Installation

```bash
# From project root
pip install -r CLIP_CROSSMODAL/requirements.txt
```

### Dependencies

- `open-clip-torch` - OpenCLIP for unified image/text encoding
- `faiss-cpu` (or `faiss-gpu`) - Similarity search
- `pandas`, `numpy` - Data processing
- `tqdm` - Progress bars
- `PyYAML` - Configuration

## Usage

### Basic Usage

```bash
python -m CLIP_CROSSMODAL.runner \
  --input input_data/tweets.parquet \
  --output output/CLIP_CROSSMODAL/
```

### With Custom Config

```bash
python -m CLIP_CROSSMODAL.runner \
  --input input_data/tweets.parquet \
  --output output/CLIP_CROSSMODAL/ \
  --config CLIP_CROSSMODAL/config/custom.yaml
```

### Regenerate All Outputs

```bash
python -m CLIP_CROSSMODAL.runner \
  --input input_data/tweets.parquet \
  --output output/CLIP_CROSSMODAL/ \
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
output/CLIP_CROSSMODAL/
├── embeddings/
│   ├── image_embeddings.npy        # CLIP image embeddings (N, 768)
│   ├── image_metadata.parquet      # Image post metadata
│   ├── text_embeddings.npy         # CLIP text embeddings (N, 768)
│   └── text_metadata.parquet       # Text post metadata
├── index/
│   ├── unified_index.faiss         # Single index for both modalities
│   ├── unified_metadata.parquet    # Combined metadata with type tracking
│   └── index_config.parquet        # Index configuration
├── similarity/
│   ├── pairs.parquet               # Similar pairs with match_type column
│   └── match_type_breakdown.parquet # Statistics by match type
└── graphs/                         # Output from CO-IMAGE graph module
```

## Match Types

The `pairs.parquet` output includes a `match_type` column:

- **`image-image`**: Both posts matched by image similarity (same as baseline)
- **`text-text`**: Both posts matched by text similarity
- **`cross`**: Image from one post matched text from another (**M3's unique capability!**)

## Configuration

### Default Configuration (`config/default.yaml`)

```yaml
pipeline: m3_clip_crossmodal
name: "M3 CLIP Cross-Modal"

embeddings:
  encoder: clip_unified
  model_name: ViT-L/14
  pretrained: openai
  batch_size: 32
  embedding_dim: 768

similarity_search:
  match_types: all           # image, text, cross, or all
  cross_modal_threshold: 0.25    # Lower for cross-modal
  within_modal_threshold: 0.80   # Higher for same-modality
  time_window_hours: 48
  top_k: 50

graph:
  edge_weighting: equal      # equal, cross_boost, separate
  cross_modal_weight_boost: 1.5
  min_match_count: 2

clustering:
  algorithm: leiden
  resolution: 1.0
```

### Key Configuration Options

#### Match Types
- `image` - Only image↔image matches (same as Co-Image baseline)
- `text` - Only text↔text matches
- `cross` - Only cross-modal matches (image↔text)
- `all` - All match types

#### Thresholds
- **Cross-modal threshold (0.25)**: Lower because CLIP image-text similarity scores are naturally lower
- **Within-modal threshold (0.80)**: Higher for same-modality comparisons

#### Edge Weighting
- `equal` - All match types weighted equally
- `cross_boost` - Boost weight for cross-modal matches
- `separate` - Analyze match types separately

## Ablation Experiments

Run ablations with different configurations:

```bash
# Cross-modal only (M3's unique capability)
python -m CLIP_CROSSMODAL.runner \
  --input input_data/tweets.parquet \
  --output output/ablations/cross_only/ \
  --config CLIP_CROSSMODAL/config/ablations.yaml \
  --experiment m3_cross_only

# Image-only (baseline comparison)
python -m CLIP_CROSSMODAL.runner \
  --input input_data/tweets.parquet \
  --output output/ablations/image_only/ \
  --config CLIP_CROSSMODAL/config/ablations.yaml \
  --experiment m3_image_only
```

### Available Experiments

See `config/ablations.yaml` for full list:

**Match Type Comparison:**
- `m3_all_types` - All match types (default)
- `m3_image_only` - Image-image only (baseline)
- `m3_text_only` - Text-text only
- `m3_cross_only` - Cross-modal only

**Threshold Sweeps:**
- `m3_cross_thresh_020` through `m3_cross_thresh_035`
- `m3_within_thresh_075` through `m3_within_thresh_090`

**CLIP Model Variants:**
- `m3_clip_vit_l14` - ViT-L/14 (default, strongest)
- `m3_clip_vit_b32` - ViT-B/32 (faster)
- `m3_clip_laion` - LAION-2B pretrained

## Important Notes

### CLIP Text Limitation
CLIP has a **77 token limit** for text. Longer texts are automatically truncated. For social media posts, this is usually sufficient.

### Cross-Modal Similarity Scores
Cross-modal (image↔text) similarity scores are naturally **lower** than within-modal scores:
- Within-modal (img↔img, text↔text): typically 0.70-0.95
- Cross-modal (img↔text): typically 0.20-0.40

This is why we use different thresholds for each type.

### Computational Requirements
- **GPU recommended** for encoding large datasets
- Memory: ~4GB for ViT-L/14 model
- Storage: Embeddings are 768-dim float32 (3KB per embedding)

## Complete Pipeline

After running this module, continue with graph construction and clustering:

```bash
# Graph Construction
python -m CO_IMAGE.graphs.cli \
  --pairs-dir output/CLIP_CROSSMODAL/similarity

# Clustering
python -m CO_IMAGE.clustering.cli \
  --edges-dir output/CLIP_CROSSMODAL/graphs
```

## Python API

```python
from CLIP_CROSSMODAL.embeddings.clip_unified import UnifiedCLIPEncoder
from CLIP_CROSSMODAL.similarity_search.unified_index import UnifiedCrossModalIndex

# Initialize encoder
encoder = UnifiedCLIPEncoder(
    model_name='ViT-L/14',
    pretrained='openai',
    device='cuda'
)

# Encode images and texts into SAME space
image_embeddings = encoder.encode_images(image_paths)
text_embeddings = encoder.encode_texts(texts)

# Build unified index
index = UnifiedCrossModalIndex(
    embedding_dim=768,
    cross_modal_threshold=0.25,
    within_modal_threshold=0.80
)

# Add embeddings with type tracking
index.add_embeddings(image_embeddings, post_ids, user_ids, modality_type='image')
index.add_embeddings(text_embeddings, post_ids, user_ids, modality_type='text')

# Find pairs with match type filtering
pairs_df = index.find_all_pairs(
    match_types=['all'],  # or ['cross'] for cross-modal only
    k=50,
    time_window_hours=48
)

# Analyze by match type
print(pairs_df['match_type'].value_counts())
```

## Directory Structure

```
CLIP_CROSSMODAL/
├── README.md                        # This file
├── runner.py                        # Main pipeline orchestrator
├── requirements.txt                 # Dependencies
├── __init__.py
│
├── config/
│   ├── default.yaml                 # Default configuration
│   └── ablations.yaml               # Ablation experiments
│
├── embeddings/
│   ├── __init__.py
│   └── clip_unified.py              # Unified CLIP encoder (images + text)
│
├── similarity_search/
│   ├── __init__.py
│   └── unified_index.py             # Type-aware FAISS index
│
├── graphs/                          # Placeholder (reuses CO-IMAGE)
│   └── __init__.py
└── clustering/                      # Placeholder (reuses CO-IMAGE)
    └── __init__.py
```

## References

- [CLIP: Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
- [Co-Image Pipeline](../CO_IMAGE/README.md)
