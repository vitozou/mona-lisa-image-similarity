# M1: Early Fusion Pipeline (Multimodal)

> **Multimodal coordination detection using concatenated image + text embeddings**

---

## Overview

This pipeline combines image and text modalities into a single fused embedding for coordination detection. Instead of analyzing images and text separately, it concatenates their embeddings into a unified representation, enabling detection of coordinated campaigns that reuse both visual and textual content.

**Key Difference from Co-Image:** Adds text embeddings (BERTweet) alongside image embeddings (CLIP), concatenates them into a single vector, and performs similarity search on the fused representation.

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
│  Text → Preprocessing → BERTweet → 768-dim vectors           │
│  Optional: OCR extraction from meme images                   │
│  Output: embeddings/text/                                    │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                     LAYER 3: FUSION                           │
│  [image_emb (768) || text_emb (768)] → 1536-dim              │
│  L2 Normalize → Optional PCA → 768-dim                       │
│  Missing text → Zero vector or Skip                          │
│  Output: embeddings/fused/                                   │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 4: SIMILARITY SEARCH                    │
│  (Reuse from Co-Image)                                       │
│  Fused embeddings → FAISS → Similar post pairs               │
│  Output: similarity/                                         │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 5: GRAPH CONSTRUCTION                   │
│  (Reuse from Co-Image)                                       │
│  Post pairs → User-user edges                                │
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

## Components to Compare (Ablations)

### Layer 1: Image Embeddings

| Component | Options | Description |
|-----------|---------|-------------|
| **Image Encoder** | CLIP ViT-L/14, DINOv2 ViT-L/14 | Reuse from Co-Image |

### Layer 2: Text Embeddings

| Component | Options | Description |
|-----------|---------|-------------|
| **Text Encoder** | BERTweet, TwHIN-BERT, Sentence-BERT | Social media text encoders |
| **Pooling** | CLS, Mean, Max | Token pooling strategy |
| **OCR Extraction** | Enabled, Disabled | Extract text from meme images |

**Text Encoder Comparison:**

| Encoder | Training Data | Best For |
|---------|---------------|----------|
| **BERTweet** | 850M English tweets | English-only analysis |
| **TwHIN-BERT** | 7B tweets (100+ languages) | Multilingual campaigns |
| **Sentence-BERT** | General text | Baseline comparison |

### Layer 3: Fusion

| Component | Options | Description |
|-----------|---------|-------------|
| **PCA Dimensions** | 512, 768, 1024, None (1536) | Dimensionality reduction |
| **Missing Modality** | Zero vector, Skip post | Handle posts without text |

### Layers 4-6: Similarity, Graph, Clustering

Reuse Co-Image components directly:
- FAISS Index: FlatIP, IVF, HNSW
- Similarity Threshold: 0.80, 0.85, 0.90, 0.95
- Time Window: 6h, 24h, 48h, 7d, None
- Edge Aggregation: count, average, top_k_avg, max
- Clustering Algorithm: Leiden, Louvain
- Resolution: 0.5 - 2.0

---

## Directory Structure

```
EARLY_FUSION/
├── README.md                        # This file
├── runner.py                        # Main pipeline orchestrator
├── requirements.txt                 # Dependencies
│
├── config/
│   ├── default.yaml                 # Default configuration
│   └── ablations.yaml               # Ablation experiment configs
│
├── embeddings/
│   ├── cli.py                       # Embedding generation CLI
│   ├── image/
│   │   └── wrapper.py               # Wraps Co-Image CLIP/DINOv2
│   └── text/
│       ├── encoder.py               # BERTweet/TwHIN-BERT encoder
│       ├── preprocessor.py          # Tweet text preprocessing
│       ├── ocr_extractor.py         # Meme text extraction (Tesseract/EasyOCR)
│       ├── shard_manager.py         # Embedding storage
│       └── utils.py                 # Helper utilities
│
├── fusion/
│   ├── cli.py                       # Fusion CLI
│   ├── concatenator.py              # [img || text] concatenation
│   ├── pca_reducer.py               # Dimensionality reduction
│   └── missing_handler.py           # Missing modality strategies
│
├── similarity_search/               # Placeholder (reuses Co-Image)
├── graphs/                          # Placeholder (reuses Co-Image)
└── clustering/                      # Placeholder (reuses Co-Image)
```

---

## Text Preprocessing

Social media text requires special preprocessing:

```python
from embeddings.text.preprocessor import TweetPreprocessor

preprocessor = TweetPreprocessor(
    demojize=True,           # 🔥 → :fire:
    normalize_mentions=True, # @JohnDoe → @USER
    remove_urls=True,        # https://... → HTTPURL
    keep_hashtags=True,      # #protest kept intact
    lowercase=False
)

processed = preprocessor.preprocess("Check this out! 🔥 @friend https://t.co/abc #trending")
# Output: "Check this out! :fire: @USER HTTPURL #trending"
```

---

## Usage

### Full Pipeline (Steps 1-3)

```bash
python -m EARLY_FUSION.runner \
  --input input_data/tweets.csv \
  --output output/early_fusion/ \
  --config EARLY_FUSION/config/default.yaml
```

### Step-by-Step

#### Step 1: Generate Image Embeddings

```bash
python -m EARLY_FUSION.embeddings.cli \
  --input input_data/tweets.csv \
  --output output/early_fusion/ \
  --modality image
```

#### Step 2: Generate Text Embeddings

```bash
python -m EARLY_FUSION.embeddings.cli \
  --input input_data/tweets.csv \
  --output output/early_fusion/ \
  --modality text
```

#### Step 3: Fuse Embeddings

```bash
python -m EARLY_FUSION.fusion.cli \
  --image-dir output/early_fusion/embeddings/image \
  --text-dir output/early_fusion/embeddings/text \
  --output output/early_fusion/embeddings/fused
```

#### Steps 4-6: Similarity Search, Graph, Clustering (Reuse Co-Image)

```bash
# Similarity Search
python -m CO_IMAGE.similarity_search.FAISS_FlatIP.cli \
  --embeddings-dir output/early_fusion/embeddings/fused

# Graph Construction
python -m CO_IMAGE.graphs.cli \
  --pairs-dir output/early_fusion/similarity

# Clustering
python -m CO_IMAGE.clustering.cli \
  --edges-dir output/early_fusion/graphs
```

---

## Input Data Format

Extends Co-Image format with `text` column:

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | string | Unique identifier for the account |
| `post_id` | string | Unique identifier for the post |
| `image_path` | string | Path to the image file |
| `text` | string | Post text/caption |
| `timestamp_utc` | datetime | When the post was created |

**Example:**
```csv
user_id,post_id,image_path,text,timestamp_utc
user_001,post_001,images/001.jpg,"Check out this view! #travel",2024-01-15T10:30:00Z
user_002,post_002,images/002.jpg,"Beautiful sunset #photography",2024-01-15T11:45:00Z
```

---

## Comparison with Co-Image

| Aspect | Co-Image | Early Fusion (M1) |
|--------|----------|-------------------|
| **Modalities** | Image only | Image + Text |
| **Embedding dim** | 768 | 1536 → 768 (after PCA) |
| **Catches** | Same/similar images | Same images AND/OR same text |
| **Misses** | Text-only coordination | Cross-modal (image↔text) |
| **Complexity** | Simpler | Additional text pipeline |

---

## Expected Results

### Hypothesis

Early Fusion will:
- **Higher recall:** Catch campaigns coordinating both image and text
- **Same precision:** Fused similarity still meaningful
- **Struggles with:** Posts missing text (image-only posts)

### What This Comparison Proves

If Early Fusion outperforms Co-Image:
- Text adds valuable signal for coordination detection
- Multimodal approaches justified

If Co-Image performs similarly:
- Image alone sufficient; text adds noise or redundancy

---

## Ablation Experiments

### Experiment 1: Text Encoder Comparison

```bash
for MODEL in bertweet twhin-bert sentence-bert; do
  python -m EARLY_FUSION.runner \
    --config EARLY_FUSION/config/ablations.yaml \
    --experiment m1_${MODEL}
done
```

### Experiment 2: PCA Dimension Sweep

```bash
for DIM in 512 768 1024 none; do
  python -m EARLY_FUSION.runner \
    --config EARLY_FUSION/config/ablations.yaml \
    --experiment m1_pca_${DIM}
done
```

### Experiment 3: Missing Modality Strategy

```bash
for STRATEGY in zero skip; do
  python -m EARLY_FUSION.runner \
    --missing-strategy $STRATEGY
done
```

---

## Dependencies

```
# Core
torch>=1.9.0
transformers>=4.20.0
sentence-transformers>=2.2.0

# Text processing
emoji>=2.0.0
regex>=2022.0.0

# OCR (optional)
pytesseract>=0.3.0
easyocr>=1.6.0

# Data & ML
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
faiss-cpu>=1.7.0

# From Co-Image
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
| embeddings/image/wrapper.py | Complete | Wraps Co-Image CLIP |
| embeddings/text/encoder.py | Complete | BERTweet, TwHIN-BERT, Sentence-BERT |
| embeddings/text/preprocessor.py | Complete | Emoji, mentions, URLs, hashtags |
| embeddings/text/ocr_extractor.py | Complete | Tesseract, EasyOCR |
| fusion/concatenator.py | Complete | [img \|\| text] with L2 norm |
| fusion/pca_reducer.py | Complete | Configurable dimensions |
| fusion/missing_handler.py | Complete | Zero vector, Skip strategies |
| runner.py | Complete | Full pipeline orchestration |
| config/*.yaml | Complete | Default + ablation configs |

---

## Related Documentation

- [Co-Image Pipeline](../CO-IMAGE/README.md) — Image-only baseline
- [Multimodal Pipelines Overview](../MULTIMODAL_PIPELINES_README.md) — All multimodal architectures
- [Main Project README](../README.md) — Research overview
