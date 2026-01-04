# Image-Based Coordination Detection Research

<img src="https://github.com/user-attachments/assets/20a89972-af31-4212-b270-1fdf06be0c7e" alt="USC Viterbi Logo" width="480" />
<img src="https://github.com/user-attachments/assets/14eb92fc-8fa1-4e93-a55a-be75b955b768" alt="USC ISI Logo" width="170" />
<img src="https://github.com/user-attachments/assets/11092de4-fd8a-4664-bc02-cc3e102acf4e" alt="HUMANS Lab Logo" width="170" />

---

> **Research project for detecting coordinated social media campaigns through image reuse patterns. This repository contains multiple pipeline implementations and ablation studies to defend design choices with empirical evidence.**

---

## Table of Contents

* [Research Overview](#research-overview)
* [Main Pipeline: Co-Image](#main-pipeline-co-image)
* [Ablation Study Design](#ablation-study-design)
  * [Pipeline-Level Ablations](#pipeline-level-ablations-alternative-architectures)
  * [Component-Level Ablations](#component-level-ablations-swapping-parts-within-co-image)
  * [Statistical Baselines](#statistical-baselines)
* [Repository Structure](#repository-structure)
* [Quick Start](#quick-start)
* [Paper Plan](#paper-plan)
* [About](#about)

---

## Research Overview

Coordinated campaigns often reuse the same visual assets across many accounts. This research develops and evaluates methods to detect such coordination by analyzing image reuse patterns and temporal alignment.

**Research Question:** *How effectively can time-bounded image similarity networks surface coordinated account communities in social media datasets?*

**Core Contributions:**
1. A reproducible, scalable pipeline for image-based coordination discovery (**Co-Image**)
2. Comprehensive ablation studies comparing alternative architectures and component choices
3. Empirical evaluation justifying design decisions with measurable results

---

## Main Pipeline: Co-Image

**[Co-Image](./Co-Image/README.md)** is our primary pipeline that:

1. Converts images into embeddings (CLIP/DINOv2)
2. Finds similar image pairs via ANN search (FAISS)
3. Builds a user-user similarity network (edges = repeated image similarity within time window)
4. Clusters the network to surface coordinated communities (Leiden/Louvain)

```
Images → Embeddings → Similarity Search → User Graph → Clustering → Coordinated Communities
```

**[Full Documentation →](./Co-Image/README.md)**

---

## Ablation Study Design

To defend our design choices, we implement controlled experiments at two levels:

### Pipeline-Level Ablations (Alternative Architectures)

These compare Co-Image against fundamentally different approaches to solve the same problem.

| ID | Pipeline Name | Architecture | Purpose |
|----|---------------|--------------|---------|
| **P1** | [Perceptual Hash Pipeline](./pipelines/P1_PerceptualHash/README.md) | pHash/dHash → Hamming Match → User Graph → Cluster | Industry baseline, no deep learning |
| **P2** | [Image-Centric Clustering](./pipelines/P2_ImageCentricClustering/README.md) | Embeddings → Cluster Images First → Map Users to Clusters | Different architecture (image-first vs user-first) |
| **P3** | [Direct Pairwise Detection](./pipelines/P3_DirectPairwise/README.md) | Embeddings → Output User Pairs Directly (no graph, no clustering) | Shows value of graph + community detection |
| **P4** | [Exact Hash Pipeline](./pipelines/P4_ExactHash/README.md) | MD5/SHA256 → Exact Match → User Graph → Cluster | Trivial baseline (byte-identical only) |

### Component-Level Ablations (Swapping Parts Within Co-Image)

These swap individual components while keeping the overall Co-Image architecture.

#### Embedding Layer

| ID | Component | Options to Compare | Documentation |
|----|-----------|-------------------|---------------|
| **C1** | Encoder Model | CLIP ViT-L/14 (baseline) vs DINOv2 ViT-L/14 | [README](./ablations/components/C1_EncoderModel/README.md) |
| **C2** | Hash Baseline | pHash (64-bit) vs dHash (128-bit) — within pipeline | [README](./ablations/components/C2_HashBaseline/README.md) |

#### Similarity Search Layer

| ID | Component | Options to Compare | Documentation |
|----|-----------|-------------------|---------------|
| **C3** | ANN Index | FAISS FlatIP (exact) vs FAISS IVF vs FAISS HNSW | [README](./ablations/components/C3_ANNIndex/README.md) |

#### Filtering Layer

| ID | Component | Options to Compare | Documentation |
|----|-----------|-------------------|---------------|
| **C4** | Similarity Threshold (τ) | 0.80, 0.85, 0.90, 0.95 | [README](./ablations/components/C4_SimilarityThreshold/README.md) |
| **C5** | Time Window | 6 hours, 24 hours, 2 days, 7 days, None (no filter) | [README](./ablations/components/C5_TimeWindow/README.md) |

#### Graph Construction Layer

| ID | Component | Options to Compare | Documentation |
|----|-----------|-------------------|---------------|
| **C6** | Edge Aggregation | Count, Average, Top-k Average, Max | [README](./ablations/components/C6_EdgeAggregation/README.md) |
| **C7** | Minimum Matches | ≥1 match vs ≥2 matches vs ≥3 matches | [README](./ablations/components/C7_MinimumMatches/README.md) |

#### Clustering Layer

| ID | Component | Options to Compare | Documentation |
|----|-----------|-------------------|---------------|
| **C8** | Clustering Algorithm | Leiden vs Louvain vs Label Propagation | [README](./ablations/components/C8_ClusteringAlgorithm/README.md) |
| **C9** | Resolution Parameter | 0.5, 0.8, 1.0, 1.2, 1.5, 2.0 | [README](./ablations/components/C9_ResolutionParameter/README.md) |

### Statistical Baselines

| ID | Baseline | Purpose | Documentation |
|----|----------|---------|---------------|
| **B1** | [Random Graph Null Model](./ablations/baselines/B1_RandomGraphNullModel/README.md) | Shuffle user-image assignments → proves clusters are statistically significant |
| **B2** | [No Temporal Filter](./ablations/baselines/B2_NoTemporalFilter/README.md) | Run with time_window = ∞ → shows temporal filtering reduces noise |

---

## Repository Structure

```
mona-lisa-image-similarity/
├── README.md                              # This file (research overview)
│
├── Co-Image/                              # Main pipeline
│   ├── README.md                          # Co-Image documentation
│   ├── embeddings/                        # Embedding generation (CLIP, DINOv2)
│   ├── similarity_search/                 # ANN search (FlatIP, IVF, HNSW)
│   ├── graphs/                            # User graph construction
│   ├── clustering/                        # Community detection
│   ├── input/                             # Input data directory
│   └── output/                            # Pipeline outputs
│
├── pipelines/                             # Pipeline-level ablations
│   ├── README.md                          # Pipelines overview
│   ├── P1_PerceptualHash/                 # pHash/dHash baseline
│   ├── P2_ImageCentricClustering/         # Image-first approach
│   ├── P3_DirectPairwise/                 # No graph/clustering
│   └── P4_ExactHash/                      # MD5/SHA256 exact match
│
└── ablations/                             # Component ablations & baselines
    ├── README.md                          # Ablations overview
    ├── components/                        # Component-level ablations
    │   ├── C1_EncoderModel/
    │   ├── C2_HashBaseline/
    │   ├── C3_ANNIndex/
    │   ├── C4_SimilarityThreshold/
    │   ├── C5_TimeWindow/
    │   ├── C6_EdgeAggregation/
    │   ├── C7_MinimumMatches/
    │   ├── C8_ClusteringAlgorithm/
    │   └── C9_ResolutionParameter/
    └── baselines/                         # Statistical baselines
        ├── B1_RandomGraphNullModel/
        └── B2_NoTemporalFilter/
```

---

## Quick Start

### Run the Main Pipeline (Co-Image)

```bash
cd Co-Image

# 1. Generate embeddings
python -m embeddings.cli --input input/images/ --output output/embeddings/

# 2. Run similarity search
python -m similarity_search.FAISS_FlatIP.cli --embeddings output/embeddings/ --output output/similarity/

# 3. Build user graph
python -m graphs.cli --matches output/similarity/ --output output/graphs/

# 4. Cluster communities
python -m clustering.cli --graph output/graphs/ --output output/clusters/
```

### Run Ablation Experiments

See individual ablation READMEs for specific instructions.

---

## Paper Plan

**Sections:**
1. **Introduction** — Motivation: coordinated campaigns and image reuse
2. **Related Work** — Similarity networks, CIB detection, coordination research
3. **Method** — Co-Image pipeline architecture and design choices
4. **Ablation Studies** — Empirical comparison of alternatives
5. **Experiments & Evaluation** — Results on real datasets
6. **Case Studies** — Qualitative inspection of detected clusters
7. **Limitations** — Memes/news confounds; similarity ≠ same operator
8. **Conclusion** — Findings and future work

---

## About

This is a HUMANS Lab research project at USC ISI focused on detecting coordinated social media campaigns through image reuse patterns. The project develops scalable pipelines and validates design choices through comprehensive ablation studies.

**Team:**
- Bryan (baseline): CLIP + FAISS pipeline
- Vito (ablation track): DINOv2 + HNSW comparisons
