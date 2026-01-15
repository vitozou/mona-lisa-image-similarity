# Multimodal Coordination Detection Pipelines (Image + Text)

<img src="https://github.com/user-attachments/assets/20a89972-af31-4212-b270-1fdf06be0c7e" alt="USC Viterbi Logo" width="480" />
<img src="https://github.com/user-attachments/assets/14eb92fc-8fa1-4e93-a55a-be75b955b768" alt="USC ISI Logo" width="170" />
<img src="https://github.com/user-attachments/assets/11092de4-fd8a-4664-bc02-cc3e102acf4e" alt="HUMANS Lab Logo" width="170" />

---

> **Extension of Co-Image to multimodal coordination detection. These pipelines combine image similarity with text similarity to catch coordination patterns that single-modality approaches miss.**

---

## ⚠️ Important Context for Implementation

### These Pipelines Are ADDITIONAL (Not Replacements)

The multimodal pipelines (M1-M4) described in this document are **in addition to** the existing image-only pipelines. The complete research structure is:

```
USER COORDINATION DETECTION RESEARCH
│
├── IMAGE-ONLY PIPELINES (Already Built)
│   ├── Co-Image (main pipeline)
│   ├── P1: Perceptual Hash
│   ├── P2: Image-Centric Clustering
│   ├── P3: Direct Pairwise
│   └── P4: Exact Hash
│
├── MULTIMODAL PIPELINES (This Document - To Be Added)
│   ├── M1: Early Fusion (image + text)
│   ├── M2: Late Fusion (image + text)
│   ├── M3: CLIP Cross-Modal (image + text)
│   └── M4: Dual Clustering (image + text)
│
└── FUTURE: VIDEO PIPELINES (TikTok - Separate Project)
    ├── Video-only
    ├── Video + Text
    └── Video + Image + Text
```

### These Pipelines REUSE Existing Image Components

**DO NOT rebuild these components.** The multimodal pipelines should import and reuse the existing image pipeline components:

| Component | Location | Reused By |
|-----------|----------|-----------|
| Image Encoder (CLIP, DINOv2) | `CO-IMAGE/embeddings/` | M1, M2, M3, M4 |
| FAISS Index (FlatIP, IVF, HNSW) | `CO-IMAGE/similarity_search/` | M1, M2, M3, M4 |
| Graph Construction | `CO-IMAGE/graphs/` | M1, M2, M3, M4 |
| Clustering (Leiden, Louvain) | `CO-IMAGE/clustering/` | M1, M2, M3, M4 |
| Time Window Filtering | `CO-IMAGE/similarity_search/` | M1, M2, M3, M4 |

**NEW components to build for multimodal:**

| Component | Purpose | Used By |
|-----------|---------|---------|
| Text Encoder (BERTweet, TwHIN-BERT) | Encode post text | M1, M2, M4 |
| Text FAISS Index | Similarity search on text | M2, M4 |
| Text Preprocessing | Handle hashtags, emojis, mentions | All |
| Fusion Logic | Combine image + text signals | M1, M2 |
| CLIP Text Encoder | Text in CLIP's shared space | M3 |
| Cluster Intersection | Combine image and text clusters | M4 |

### Research Goal: Comparison

The purpose of adding multimodal pipelines is to **compare** approaches and answer:

1. **Image-only vs Multimodal:** Does adding text improve coordination detection?
2. **Which fusion strategy works best:** M1 vs M2 vs M3 vs M4?
3. **Which text encoder works best:** BERTweet vs TwHIN-BERT vs Sentence-BERT?

All pipelines should output results in the same format so they can be compared directly.

---

## Table of Contents

* [Why Multimodal?](#why-multimodal)
* [Pipeline Overview](#pipeline-overview)
* [Pipeline M1: Early Fusion](#pipeline-m1-early-fusion-concatenated-embeddings)
* [Pipeline M2: Late Fusion](#pipeline-m2-late-fusion-score-level-combination)
* [Pipeline M3: CLIP Cross-Modal](#pipeline-m3-clip-cross-modal-unified-space)
* [Pipeline M4: Dual Clustering](#pipeline-m4-dual-clustering-intersection)
* [Text Embedding Models](#text-embedding-models)
* [Ablation Study Design](#ablation-study-design)
* [Implementation Guide](#implementation-guide)
* [Repository Structure](#repository-structure)
* [Quick Start](#quick-start)

---

## Why Multimodal?

Coordinated campaigns don't just reuse images—they also coordinate text messaging. Single-modality detection misses:

| Coordination Pattern | Image-Only | Text-Only | Multimodal |
|---------------------|------------|-----------|------------|
| Same image, same caption | ✅ | ✅ | ✅ |
| Same image, different caption | ✅ | ❌ | ✅ |
| Different image, same caption | ❌ | ✅ | ✅ |
| User A's image matches User B's text | ❌ | ❌ | ✅ (M3 only) |

**Research shows:** Multimodal approaches capture coordination patterns invisible to single-modality detection. Campaigns increasingly coordinate visual narratives while varying text, or vice versa.

---

## Pipeline Overview

| Pipeline | Architecture | Complexity | Best For |
|----------|--------------|------------|----------|
| **M1: Early Fusion** | Concat embeddings → Single index | Medium | Posts with both image AND text |
| **M2: Late Fusion** | Separate indexes → Combine scores | **Easiest** | Extending existing image pipeline |
| **M3: CLIP Cross-Modal** | CLIP shared space for both modalities | Medium | Detecting image↔text coordination |
| **M4: Dual Clustering** | Two full pipelines → Intersect results | High | High-precision detection |

### Architecture Comparison

```
IMAGE-ONLY (Baseline Co-Image):
Images → Embeddings → FAISS → User Graph → Clusters

M1 (Early Fusion):
Images → Img Emb ─┐
                  ├→ Concatenate → FAISS → User Graph → Clusters
Text → Text Emb ──┘

M2 (Late Fusion):
Images → Img Emb → FAISS → sim_img ─┐
                                     ├→ Combine Scores → User Graph → Clusters
Text → Text Emb → FAISS → sim_text ─┘

M3 (CLIP Cross-Modal):
Images → CLIP Img Encoder ─┐
                           ├→ Single FAISS (shared space) → User Graph → Clusters
Text → CLIP Text Encoder ──┘

M4 (Dual Clustering):
Images → Full Pipeline → image_clusters ─┐
                                          ├→ Intersection → Final Clusters
Text → Full Pipeline → text_clusters ────┘
```

---

## Pipeline M1: Early Fusion (Concatenated Embeddings)

Combines image and text into a **single unified embedding** before similarity search.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               M1: EARLY FUSION                               │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  LAYER 1: Embeddings (Parallel)                              │
│  ├── Image Encoder                                           │
│  │   └── Options: CLIP ViT-L/14, DINOv2 ViT-L/14            │
│  ├── Text Encoder                                            │
│  │   └── Options: BERTweet, TwHIN-BERT, Sentence-BERT       │
│  │                                                           │
│  LAYER 2: Fusion                                             │
│  ├── Concatenate: [img_emb (768) || text_emb (768)]         │
│  ├── L2 Normalize                                            │
│  ├── Component: PCA Reduction                                │
│  │   └── Options: 512-dim, 768-dim, 1024-dim, None          │
│  ├── Component: Missing Modality Handling                    │
│  │   └── Options: Zero vector, Learned token, Skip post     │
│  │                                                           │
│  LAYER 3: Similarity Search                                  │
│  ├── Component: ANN Index                                    │
│  │   └── Options: FAISS FlatIP, FAISS IVF, FAISS HNSW       │
│  ├── Component: Similarity Threshold (τ)                     │
│  │   └── Options: 0.80, 0.85, 0.90, 0.95                    │
│  ├── Component: Time Window                                  │
│  │   └── Options: 6h, 24h, 48h, 7d, None                    │
│  │                                                           │
│  LAYER 4: Graph Construction                                 │
│  ├── Component: Edge Aggregation                             │
│  │   └── Options: Count, Average, Top-k Average, Max        │
│  ├── Component: Minimum Matches                              │
│  │   └── Options: ≥1, ≥2, ≥3                                │
│  │                                                           │
│  LAYER 5: Clustering                                         │
│  ├── Component: Algorithm                                    │
│  │   └── Options: Leiden, Louvain, Label Propagation        │
│  ├── Component: Resolution                                   │
│  │   └── Options: 0.5, 0.8, 1.0, 1.2, 1.5, 2.0              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### M1-Specific Ablations

| Layer | Component | Options |
|-------|-----------|---------|
| Embeddings | Image Encoder | CLIP ViT-L/14, DINOv2 ViT-L/14 |
| Embeddings | Text Encoder | BERTweet, TwHIN-BERT, Sentence-BERT |
| Fusion | PCA Dimensions | 512, 768, 1024, None (1536) |
| Fusion | Missing Modality | Zero vector, Learned token, Skip post |

### Pros & Cons

| Pros | Cons |
|------|------|
| Single index (simpler retrieval) | Requires dimensionality reduction |
| Captures cross-modal interactions | Struggles with missing modalities |
| Unified similarity score | Different embedding scales can bias results |

---

## Pipeline M2: Late Fusion (Score-Level Combination)

Keeps image and text **completely separate** until combining similarity scores at the end.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               M2: LATE FUSION                                │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  BRANCH A: Image Track                                       │
│  ├── Image Encoder                                           │
│  │   └── Options: CLIP ViT-L/14, DINOv2 ViT-L/14            │
│  ├── FAISS Index (images)                                   │
│  ├── Component: Image Similarity Threshold                   │
│  │   └── Options: 0.80, 0.85, 0.90, 0.95                    │
│  └── Output: sim_img(user1, user2)                          │
│                                                              │
│  BRANCH B: Text Track                                        │
│  ├── Text Encoder                                            │
│  │   └── Options: BERTweet, TwHIN-BERT, Sentence-BERT       │
│  ├── FAISS Index (text)                                     │
│  ├── Component: Text Similarity Threshold                    │
│  │   └── Options: 0.70, 0.80, 0.85, 0.90                    │
│  └── Output: sim_text(user1, user2)                         │
│                                                              │
│  LAYER: Score Combination                                    │
│  ├── Component: Fusion Method                                │
│  │   └── Options:                                           │
│  │       - Weighted Avg: α × sim_img + (1-α) × sim_text     │
│  │       - Max: max(sim_img, sim_text)                      │
│  │       - Geometric Mean: √(sim_img × sim_text)            │
│  │       - Harmonic Mean: 2/(1/sim_img + 1/sim_text)        │
│  ├── Component: Weight (α) [for Weighted Avg]                │
│  │   └── Options: 0.3, 0.5, 0.7                             │
│  ├── Component: Time Window                                  │
│  │   └── Options: 6h, 24h, 48h, 7d, None                    │
│  │                                                           │
│  LAYER: Graph Construction                                   │
│  ├── Component: Edge Aggregation                             │
│  │   └── Options: Count, Average, Top-k Average, Max        │
│  ├── Component: Minimum Matches                              │
│  │   └── Options: ≥1, ≥2, ≥3                                │
│  │                                                           │
│  LAYER: Clustering                                           │
│  ├── Component: Algorithm                                    │
│  │   └── Options: Leiden, Louvain, Label Propagation        │
│  ├── Component: Resolution                                   │
│  │   └── Options: 0.5, 0.8, 1.0, 1.2, 1.5, 2.0              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### M2-Specific Ablations

| Layer | Component | Options |
|-------|-----------|---------|
| Image Track | Image Encoder | CLIP ViT-L/14, DINOv2 ViT-L/14 |
| Image Track | Image Threshold | 0.80, 0.85, 0.90, 0.95 |
| Text Track | Text Encoder | BERTweet, TwHIN-BERT, Sentence-BERT |
| Text Track | Text Threshold | 0.70, 0.80, 0.85, 0.90 |
| Score Combination | Fusion Method | Weighted Avg, Max, Geometric Mean, Harmonic Mean |
| Score Combination | Weight (α) | 0.3, 0.5, 0.7 |

### Fusion Method Comparison

| Method | Formula | Best For |
|--------|---------|----------|
| **Weighted Avg** | `α × sim_img + (1-α) × sim_text` | General use, tunable |
| **Max** | `max(sim_img, sim_text)` | Catch users coordinated in EITHER modality |
| **Geometric Mean** | `√(sim_img × sim_text)` | Require coordination in BOTH modalities |
| **Harmonic Mean** | `2/(1/sim_img + 1/sim_text)` | Penalize low scores in either modality |

### Pros & Cons

| Pros | Cons |
|------|------|
| **Easiest to implement** (extends existing pipeline) | Two separate indexes (more memory) |
| Handles missing modalities naturally | Can't capture cross-modal interactions |
| Interpretable (see which modality contributed) | Need to tune thresholds for each modality |

---

## Pipeline M3: CLIP Cross-Modal (Unified Space)

Uses CLIP's **shared embedding space** to detect when one user's IMAGE matches another user's TEXT.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               M3: CLIP CROSS-MODAL                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  LAYER 1: CLIP Embeddings                                    │
│  ├── Images → CLIP Image Encoder → emb (512-dim)            │
│  ├── Text → CLIP Text Encoder → emb (512-dim)               │
│  │   └── (Both modalities in SAME embedding space!)         │
│  ├── Component: CLIP Model                                   │
│  │   └── Options: OpenCLIP ViT-L/14, SigLIP, CLIP ViT-B/32  │
│  │                                                           │
│  LAYER 2: Unified Similarity Search                          │
│  ├── Single FAISS Index (all embeddings together)           │
│  ├── Can match: image↔image, text↔text, image↔text          │
│  ├── Component: Match Types to Include                       │
│  │   └── Options:                                           │
│  │       - img↔img only (same as baseline)                  │
│  │       - text↔text only                                   │
│  │       - img↔text only (cross-modal)                      │
│  │       - all types                                        │
│  ├── Component: Similarity Threshold                         │
│  │   └── Options: 0.20, 0.25, 0.30, 0.35                    │
│  │   └── (Cross-modal similarity is LOWER than within-modal)│
│  ├── Component: Time Window                                  │
│  │   └── Options: 6h, 24h, 48h, 7d, None                    │
│  │                                                           │
│  LAYER 3: Graph Construction                                 │
│  ├── Component: Edge Weighting by Match Type                 │
│  │   └── Options:                                           │
│  │       - Equal weight for all match types                 │
│  │       - Higher weight for cross-modal matches            │
│  │       - Separate graphs per match type                   │
│  ├── Component: Edge Aggregation                             │
│  │   └── Options: Count, Average, Top-k Average, Max        │
│  ├── Component: Minimum Matches                              │
│  │   └── Options: ≥1, ≥2, ≥3                                │
│  │                                                           │
│  LAYER 4: Clustering                                         │
│  ├── Component: Algorithm                                    │
│  │   └── Options: Leiden, Louvain, Label Propagation        │
│  ├── Component: Resolution                                   │
│  │   └── Options: 0.5, 0.8, 1.0, 1.2, 1.5, 2.0              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### M3-Specific Ablations

| Layer | Component | Options |
|-------|-----------|---------|
| Embeddings | CLIP Model | OpenCLIP ViT-L/14, SigLIP-base, CLIP ViT-B/32 |
| Similarity Search | Match Types | img↔img, text↔text, img↔text, all |
| Similarity Search | Cross-Modal Threshold | 0.20, 0.25, 0.30, 0.35 |
| Graph Construction | Edge Weighting | Equal, Cross-modal boost, Separate graphs |

### Cross-Modal Coordination Examples

This pipeline uniquely detects:
- User A posts **image of protest** → User B posts **"Join the march today!"**
- User A posts **product screenshot** → User B posts **product description text**
- Coordinated campaigns where some accounts post images, others post text

### Pros & Cons

| Pros | Cons |
|------|------|
| Detects cross-modal coordination | Lower similarity scores (harder to threshold) |
| Single index for all content | CLIP text encoder limited (77 tokens) |
| Leverages pre-trained alignment | Not optimal for social media text |

---

## Pipeline M4: Dual Clustering (Intersection)

Runs **two complete pipelines** (image and text), then finds users flagged by BOTH.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               M4: DUAL CLUSTERING                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  BRANCH A: Image Pipeline (Full Co-Image)                    │
│  ├── Images → CLIP/DINOv2 → FAISS → User Graph → Leiden     │
│  ├── Component: Image Encoder                                │
│  │   └── Options: CLIP ViT-L/14, DINOv2 ViT-L/14            │
│  ├── All Co-Image ablations apply here                      │
│  └── Output: image_clusters = {cluster_id → [user_ids]}     │
│                                                              │
│  BRANCH B: Text Pipeline (Parallel)                          │
│  ├── Text → BERTweet/TwHIN-BERT → FAISS → User Graph → Leiden│
│  ├── Component: Text Encoder                                 │
│  │   └── Options: BERTweet, TwHIN-BERT, Sentence-BERT       │
│  ├── Component: Text Similarity Threshold                    │
│  │   └── Options: 0.70, 0.80, 0.85, 0.90                    │
│  └── Output: text_clusters = {cluster_id → [user_ids]}      │
│                                                              │
│  LAYER: Cluster Intersection                                 │
│  ├── Component: Intersection Rule                            │
│  │   └── Options:                                           │
│  │       - Strict AND: user in BOTH image AND text cluster  │
│  │       - Relaxed OR: user in EITHER image OR text cluster │
│  │       - Weighted: score by cluster overlap               │
│  ├── Component: Cluster Matching Method                      │
│  │   └── Options:                                           │
│  │       - User overlap: clusters with shared users         │
│  │       - Temporal overlap: clusters with same time period │
│  │       - Both                                             │
│  ├── Component: Minimum Overlap Threshold                    │
│  │   └── Options: 30%, 50%, 70%, 90%                        │
│  │                                                           │
│  OUTPUT: Final coordinated user groups                       │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### M4-Specific Ablations

| Layer | Component | Options |
|-------|-----------|---------|
| Image Pipeline | Image Encoder | CLIP ViT-L/14, DINOv2 ViT-L/14 |
| Text Pipeline | Text Encoder | BERTweet, TwHIN-BERT, Sentence-BERT |
| Text Pipeline | Text Threshold | 0.70, 0.80, 0.85, 0.90 |
| Intersection | Intersection Rule | Strict (AND), Relaxed (OR), Weighted |
| Intersection | Cluster Matching | User overlap, Temporal overlap, Both |
| Intersection | Overlap Threshold | 30%, 50%, 70%, 90% |

### Intersection Rules Explained

| Rule | Logic | Result |
|------|-------|--------|
| **Strict (AND)** | User must be in image cluster AND text cluster | High precision, low recall |
| **Relaxed (OR)** | User in image cluster OR text cluster | High recall, lower precision |
| **Weighted** | Score = (img_cluster_score + text_cluster_score) / 2 | Balanced |

### Pros & Cons

| Pros | Cons |
|------|------|
| **Highest precision** (multi-modal confirmation) | Most complex implementation |
| Can analyze modality contributions separately | Two full pipelines = 2x compute |
| Robust to single-modality noise | May miss single-modality coordination |

---

## Text Embedding Models

Choosing the right text encoder is critical for social media coordination detection.

### Recommended Models

| Model | Training Data | Dimensions | Best For |
|-------|---------------|------------|----------|
| **BERTweet** | 850M English tweets | 768 | English-only analysis |
| **TwHIN-BERT** | 7B tweets (100+ languages) | 768 | Multilingual campaigns |
| **Sentence-BERT** | General text | 384-768 | Baseline comparison |
| **CLIP Text** | 400M image-caption pairs | 512 | Cross-modal (M3 only) |

### Why Social Media-Specific Models?

General models fail on social media because:
- **Hashtags:** `#BlackLivesMatter` needs semantic understanding
- **Mentions:** `@user` patterns matter for coordination
- **Emojis:** 🔥🚀💯 carry meaning
- **Short text:** Tweets are ~15 words on average
- **Informal language:** Abbreviations, slang, typos

### Text Preprocessing Pipeline

```python
def preprocess_social_text(text):
    """
    Preprocessing for social media coordination detection.
    Store extracted entities separately for additional analysis.
    """
    # 1. Extract and store URLs (for URL-based coordination)
    urls = extract_urls(text)
    text = replace_urls(text, "HTTPURL")
    
    # 2. Extract and store mentions (for mention network)
    mentions = extract_mentions(text)
    text = replace_mentions(text, "@USER")
    
    # 3. Extract and store hashtags (for hashtag co-occurrence)
    hashtags = extract_hashtags(text)
    # Optionally segment: #BlackLivesMatter → "Black Lives Matter"
    
    # 4. Convert emojis to text descriptions
    text = emoji.demojize(text)  # 🔥 → :fire:
    
    # 5. Normalize Unicode and whitespace
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    
    return {
        "processed_text": text,
        "urls": urls,
        "mentions": mentions,
        "hashtags": hashtags
    }
```

### Installation

```bash
# BERTweet
pip install transformers torch
# Model: vinai/bertweet-base

# TwHIN-BERT
pip install transformers torch
# Model: Twitter/twhin-bert-base

# Sentence-BERT
pip install sentence-transformers
# Model: all-MiniLM-L6-v2 (fast) or all-mpnet-base-v2 (accurate)
```

---

## Ablation Study Design

### Complete Ablation Matrix

#### Shared Across All Pipelines (M1-M4)

| Component | Options | Priority |
|-----------|---------|----------|
| Text Encoder | BERTweet, TwHIN-BERT, Sentence-BERT | 🔥 Critical |
| Time Window | 6h, 24h, 48h, 7d, None | 🔥 Critical |
| Clustering Algorithm | Leiden, Louvain | ⭐ Important |

#### M1-Specific (Early Fusion)

| Component | Options | Priority |
|-----------|---------|----------|
| PCA Dimensions | 512, 768, 1024, None | 🔥 Critical |
| Missing Modality | Zero vector, Learned token, Skip | ⭐ Important |

#### M2-Specific (Late Fusion)

| Component | Options | Priority |
|-----------|---------|----------|
| Fusion Method | Weighted Avg, Max, Geometric Mean | 🔥 Critical |
| Weight (α) | 0.3, 0.5, 0.7 | 🔥 Critical |
| Image Threshold | 0.80, 0.85, 0.90, 0.95 | ⭐ Important |
| Text Threshold | 0.70, 0.80, 0.85, 0.90 | ⭐ Important |

#### M3-Specific (CLIP Cross-Modal)

| Component | Options | Priority |
|-----------|---------|----------|
| Match Types | img↔img, text↔text, img↔text, all | 🔥 Critical |
| Cross-Modal Threshold | 0.20, 0.25, 0.30, 0.35 | 🔥 Critical |
| CLIP Model | OpenCLIP ViT-L/14, SigLIP | ⭐ Important |

#### M4-Specific (Dual Clustering)

| Component | Options | Priority |
|-----------|---------|----------|
| Intersection Rule | Strict (AND), Relaxed (OR), Weighted | 🔥 Critical |
| Overlap Threshold | 30%, 50%, 70%, 90% | ⭐ Important |

### Recommended Experiment Order

```
PHASE 1: Baseline Comparison
├── Run image-only Co-Image (existing baseline)
├── Run text-only pipeline (BERTweet → FAISS → Leiden)
└── Compare: What does each modality catch?

PHASE 2: Late Fusion (M2) — Easiest to Implement
├── M2 with α=0.5 (equal weight)
├── M2 with α=0.3, 0.7 (weight sweep)
├── M2 with Max fusion
├── M2 with Geometric Mean fusion
└── Compare: Which fusion method works best?

PHASE 3: Other Architectures (If Time Permits)
├── M1: Early Fusion with PCA=768
├── M3: CLIP Cross-Modal with all match types
├── M4: Dual Clustering with Strict AND
└── Compare: Do different architectures catch different coordination?

PHASE 4: Text Encoder Comparison
├── Best pipeline with BERTweet
├── Best pipeline with TwHIN-BERT
├── Best pipeline with Sentence-BERT
└── Compare: Which encoder works best?
```

---

## Implementation Guide

### M2 (Late Fusion) - Quickstart

This is the easiest to implement on top of your existing Co-Image pipeline.

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# === EXISTING: Your image pipeline ===
# image_embeddings = your_clip_model.encode(images)
# image_index = faiss.IndexFlatIP(768)
# image_index.add(image_embeddings)

# === NEW: Add text pipeline ===

# 1. Load text encoder
text_model = SentenceTransformer('vinai/bertweet-base')

# 2. Encode text
text_embeddings = text_model.encode(
    preprocessed_texts, 
    normalize_embeddings=True,
    show_progress_bar=True
)

# 3. Create text index
text_index = faiss.IndexFlatIP(768)
text_index.add(text_embeddings.astype('float32'))

# 4. Combined similarity function
def get_multimodal_similarity(
    user1_posts, 
    user2_posts, 
    alpha=0.5,
    fusion='weighted_avg'
):
    """
    Compute multimodal similarity between two users.
    
    Args:
        user1_posts: List of post indices for user 1
        user2_posts: List of post indices for user 2
        alpha: Weight for image similarity (1-alpha for text)
        fusion: 'weighted_avg', 'max', 'geometric', 'harmonic'
    """
    # Get image similarities
    img_sims = compute_pairwise_similarity(
        image_embeddings[user1_posts],
        image_embeddings[user2_posts]
    )
    
    # Get text similarities
    text_sims = compute_pairwise_similarity(
        text_embeddings[user1_posts],
        text_embeddings[user2_posts]
    )
    
    # Handle missing modalities
    img_sim = np.mean(img_sims) if len(img_sims) > 0 else None
    text_sim = np.mean(text_sims) if len(text_sims) > 0 else None
    
    if img_sim is None and text_sim is None:
        return 0.0
    if img_sim is None:
        return text_sim
    if text_sim is None:
        return img_sim
    
    # Combine scores
    if fusion == 'weighted_avg':
        return alpha * img_sim + (1 - alpha) * text_sim
    elif fusion == 'max':
        return max(img_sim, text_sim)
    elif fusion == 'geometric':
        return np.sqrt(img_sim * text_sim)
    elif fusion == 'harmonic':
        return 2 * img_sim * text_sim / (img_sim + text_sim + 1e-8)
    else:
        raise ValueError(f"Unknown fusion method: {fusion}")
```

### M1 (Early Fusion) - Implementation

```python
from sklearn.decomposition import PCA

# 1. Get embeddings
image_emb = clip_model.encode_image(images)  # (N, 768)
text_emb = text_model.encode(texts)           # (N, 768)

# 2. Normalize each modality
image_emb = image_emb / np.linalg.norm(image_emb, axis=1, keepdims=True)
text_emb = text_emb / np.linalg.norm(text_emb, axis=1, keepdims=True)

# 3. Handle missing modalities
# Replace missing with zeros (or learned token)
image_emb[missing_image_mask] = 0
text_emb[missing_text_mask] = 0

# 4. Concatenate
fused_emb = np.concatenate([image_emb, text_emb], axis=1)  # (N, 1536)

# 5. Optional: PCA reduction
pca = PCA(n_components=768)
fused_emb = pca.fit_transform(fused_emb)

# 6. Normalize final embeddings
fused_emb = fused_emb / np.linalg.norm(fused_emb, axis=1, keepdims=True)

# 7. Create index
fused_index = faiss.IndexFlatIP(768)
fused_index.add(fused_emb.astype('float32'))
```

### M3 (CLIP Cross-Modal) - Implementation

```python
import open_clip

# 1. Load CLIP
model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')
tokenizer = open_clip.get_tokenizer('ViT-L-14')

# 2. Encode images
image_features = model.encode_image(preprocessed_images)
image_features = image_features / image_features.norm(dim=-1, keepdim=True)

# 3. Encode text (in SAME space!)
text_tokens = tokenizer(texts)
text_features = model.encode_text(text_tokens)
text_features = text_features / text_features.norm(dim=-1, keepdim=True)

# 4. Create unified index
all_embeddings = np.concatenate([
    image_features.numpy(),
    text_features.numpy()
], axis=0)

# Track which embeddings are images vs text
embedding_types = ['image'] * len(image_features) + ['text'] * len(text_features)

unified_index = faiss.IndexFlatIP(512)
unified_index.add(all_embeddings.astype('float32'))

# 5. Query with match type filtering
def search_with_type_filter(query_emb, query_type, match_types=['image', 'text']):
    """Search and filter by match type."""
    distances, indices = unified_index.search(query_emb, k=100)
    
    filtered = []
    for dist, idx in zip(distances[0], indices[0]):
        if embedding_types[idx] in match_types:
            filtered.append((idx, dist))
    
    return filtered
```

---

## Repository Structure

```
MULTIMODAL/
├── README.md                              # This file
│
├── M1_EARLY_FUSION/                       # Early fusion pipeline
│   ├── embeddings/
│   │   ├── image_encoder.py               # CLIP/DINOv2
│   │   └── text_encoder.py                # BERTweet/TwHIN-BERT
│   ├── fusion/
│   │   ├── concatenate.py                 # Embedding concatenation
│   │   └── pca_reduction.py               # Dimensionality reduction
│   ├── similarity_search/                 # FAISS on fused embeddings
│   ├── graphs/                            # User graph construction
│   └── clustering/                        # Community detection
│
├── M2_LATE_FUSION/                        # Late fusion pipeline
│   ├── image_track/                       # Uses Co-Image
│   ├── text_track/
│   │   ├── embeddings/                    # Text encoding
│   │   └── similarity_search/             # Text FAISS index
│   ├── fusion/
│   │   └── score_combination.py           # Weighted avg, max, etc.
│   ├── graphs/
│   └── clustering/
│
├── M3_CLIP_CROSSMODAL/                    # CLIP cross-modal pipeline
│   ├── embeddings/
│   │   └── clip_unified.py                # Both modalities via CLIP
│   ├── similarity_search/
│   │   └── unified_index.py               # Single index, type filtering
│   ├── graphs/
│   └── clustering/
│
├── M4_DUAL_CLUSTERING/                    # Dual clustering pipeline
│   ├── image_pipeline/                    # Full Co-Image
│   ├── text_pipeline/                     # Full text pipeline
│   ├── intersection/
│   │   └── cluster_matching.py            # AND/OR/Weighted rules
│   └── output/
│
├── shared/                                # Shared utilities
│   ├── text_preprocessing.py              # Social media text processing
│   ├── missing_modality.py                # Handle incomplete posts
│   └── evaluation.py                      # Metrics and comparison
│
└── experiments/                           # Ablation configurations
    ├── m1_ablations.yaml
    ├── m2_ablations.yaml
    ├── m3_ablations.yaml
    └── m4_ablations.yaml
```

---

## Quick Start

### Prerequisites

```bash
# Core dependencies (add to existing)
pip install sentence-transformers emoji

# For TwHIN-BERT
pip install transformers

# For BERTweet
pip install transformers torch
```

### Run Late Fusion (M2) - Recommended Starting Point

```bash
# Run with default settings (BERTweet + α=0.5)
python3 -m MULTIMODAL.M2_LATE_FUSION.runner --input input_data/

# Sweep fusion weights
python3 -m MULTIMODAL.M2_LATE_FUSION.runner --input input_data/ --alpha 0.3 0.5 0.7

# Try different fusion methods
python3 -m MULTIMODAL.M2_LATE_FUSION.runner --input input_data/ --fusion weighted_avg max geometric
```

### Input Data Format

Extend existing format with `text` column:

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
user_001,post_001,images/001.jpg,"Check out this amazing view! #travel #sunset",2024-01-15T10:30:00Z
user_002,post_002,images/002.jpg,"Beautiful sunset today #sunset #photography",2024-01-15T11:45:00Z
```

---

## References

**Multimodal Coordination Detection:**
- Luceri & Ferrara (2025). "Coordinated Inauthentic Behavior on TikTok: Challenges and Opportunities"
- Mannocci et al. (2025). "Multimodal Coordinated Online Behavior: Trade-offs and Strategies"
- Pacheco et al. (ICWSM 2021). "Uncovering Coordinated Networks on Social Media"

**Text Embedding Models:**
- Nguyen et al. (EMNLP 2020). "BERTweet: A Pre-trained Language Model for English Tweets"
- Zhang et al. (KDD 2023). "TwHIN-BERT: A Socially-Enriched Pre-trained Language Model"

**Multimodal Models:**
- Radford et al. (2021). "Learning Transferable Visual Models From Natural Language Supervision" (CLIP)
- Zhai et al. (2023). "Sigmoid Loss for Language Image Pre-Training" (SigLIP)

---

## About

This is an extension of the Co-Image research project at USC ISI HUMANS Lab, adding multimodal (image + text) coordination detection capabilities.
