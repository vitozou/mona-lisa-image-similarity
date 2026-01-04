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
* [Visualizations](#visualizations)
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
├── input_data/                            # Place your input data here
│   └── metadata.parquet                   # Your dataset (CSV or Parquet)
│
├── pipelines/                             # Unified pipeline runner
│   ├── runner.py                          # Main entry point
│   ├── config/
│   │   ├── default.yaml                   # Practitioner defaults
│   │   └── experiments.yaml               # Research ablation configs
│   ├── scripts/
│   │   └── compare_results.py             # Cross-experiment comparison
│   └── viz/                               # Visualization module
│       ├── generator.py                   # Auto-generates all visualizations
│       └── plots/                         # Individual visualizers
│
├── CO-IMAGE/                              # Main pipeline (graph-based)
│   ├── embeddings/                        # Embedding generation (CLIP, DINOv2)
│   ├── similarity_search/                 # ANN search (FlatIP, IVF, HNSW)
│   ├── graphs/                            # User graph construction
│   └── clustering/                        # Community detection
│
├── EXACT_HASH/                            # Cryptographic hashing pipeline
│   ├── hashing/                           # MD5/SHA256 hash computation
│   └── matching/                          # Exact match detection
│
├── PERCEPTUAL_HASH/                       # Perceptual hashing pipeline
│   ├── hasher.py                          # pHash/dHash computation
│   └── matching/                          # Hamming distance matching
│
├── DIRECT_PAIRWISE/                       # Direct pairwise comparison
│   ├── embeddings/                        # Uses CO-IMAGE embeddings
│   ├── similarity_search/                 # Pairwise similarity search
│   └── pair_extraction/                   # User pair aggregation
│
├── IMAGE-CENTRIC_CLUSTERING/              # Clustering-first approach
│   ├── embeddings/                        # Uses CO-IMAGE embeddings
│   ├── clustering/                        # HDBSCAN image clustering
│   ├── user_mapping/                      # Map clusters to users
│   └── coordination/                      # Detect coordinated users
│
└── output/                                # Pipeline outputs
    ├── user_pairs.parquet                 # Final coordinated pairs
    └── experiments/                       # Per-experiment outputs
```

---

## Quick Start

### Prerequisites

```bash
# Install core dependencies
pip install torch torchvision transformers faiss-cpu pandas numpy pyyaml tqdm pillow imagehash hdbscan

# Install visualization dependencies
pip install matplotlib plotly pyvis networkx scikit-learn

# For GPU support (recommended)
pip install faiss-gpu
```

### Input Data Format

Place your data in the `input_data/` folder. The pipeline expects a CSV or Parquet file with these columns:

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | string | Unique identifier for the account |
| `post_id` | string | Unique identifier for the post |
| `image_path` | string | Path to the image file |
| `timestamp_utc` | datetime | When the post was created |

**Example `input_data/metadata.csv`:**
```csv
user_id,post_id,image_path,timestamp_utc
user_001,post_123,input_data/images/img001.jpg,2024-01-15 10:30:00
user_002,post_456,input_data/images/img002.jpg,2024-01-15 11:45:00
```

---

### For Practitioners: Simple Coordination Detection

If you just want to detect coordinated accounts sharing similar images:

```bash
# Run with default settings (CLIP embeddings + pairwise similarity)
python3 -m pipelines.runner --input input_data/

# Results will be in output/user_pairs.parquet
```

**Output:** A file with user pairs and their coordination scores:

| Column | Description |
|--------|-------------|
| `user_a` | First user in pair |
| `user_b` | Second user in pair |
| `match_count` | Number of similar images shared |
| `avg_similarity` | Average similarity score |

---

### For Researchers: Running Experiments

The unified runner supports multiple pipelines and ablation configurations.

#### List Available Experiments

```bash
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --list
```

**Available Pipelines:**
| Pipeline | Description |
|----------|-------------|
| `exact_hash` | Cryptographic hashing (MD5/SHA256) - byte-identical only |
| `perceptual_hash` | Perceptual hashing (pHash/dHash) - tolerates minor edits |
| `direct_pairwise` | Neural embeddings (CLIP/DINOv2) + pairwise similarity |
| `image_centric_clustering` | Neural embeddings + HDBSCAN clustering |

#### Run a Single Experiment

```bash
# Run exact hash pipeline
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --experiment exact_hash

# Run CLIP-based pairwise detection
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --experiment direct_pairwise_clip

# Run DINOv2 with clustering
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --experiment clustering_dinov2
```

#### Run Experiment Groups

```bash
# Compare all pipeline approaches
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --group all_pipelines

# Compare CLIP vs DINOv2 encoders
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --group encoder_comparison

# Analyze threshold sensitivity
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --group threshold_sensitivity

# Run all experiments
python3 -m pipelines.runner --config pipelines/config/experiments.yaml --all
```

#### Compare Results Across Experiments

```bash
# Generate comparison report
python3 -m pipelines.scripts.compare_results --output-dir output/experiments/

# Save comparison to JSON
python3 -m pipelines.scripts.compare_results --output-dir output/experiments/ --save-report comparison.json

# Generate combined user pairs with detection sources
python3 -m pipelines.scripts.compare_results --output-dir output/experiments/ --save-combined combined_pairs.parquet
```

---

### Run Individual Pipeline Layers (Advanced)

For fine-grained control, run pipeline layers individually:

#### EXACT_HASH Pipeline
```bash
# Layer 1: Compute hashes
python3 -m EXACT_HASH.hashing.cli --input input_data/metadata.parquet --algorithm md5

# Layer 2: Find exact matches
python3 -m EXACT_HASH.matching.cli --hashes-dir output/hashes/md5
```

#### DIRECT_PAIRWISE Pipeline
```bash
# Layer 1: Generate embeddings
python3 -m DIRECT_PAIRWISE.embeddings.cli --input input_data/metadata.parquet --encoder clip

# Layer 2: Find similar pairs
python3 -m DIRECT_PAIRWISE.similarity_search.cli --embeddings-dir output/embeddings/clip --threshold 0.85

# Layer 3: Aggregate to user pairs
python3 -m DIRECT_PAIRWISE.pair_extraction.cli --pairs-dir output/similarity
```

#### PERCEPTUAL_HASH Pipeline
```bash
# Layer 1: Compute perceptual hashes
python3 -m PERCEPTUAL_HASH.cli --input input_data/metadata.parquet --algorithm phash

# Layer 2: Find similar pairs
python3 -m PERCEPTUAL_HASH.matching.cli --hashes-dir output/hashes/phash --threshold 10
```

---

## Visualizations

The pipeline automatically generates visualizations after each run to help verify results and create publication-ready figures.

### Automatic Visualization Generation

Visualizations are generated by default. Use `--no-viz` to disable:

```bash
# Default: visualizations auto-generated
python3 -m pipelines.runner --input input_data/

# Disable visualizations
python3 -m pipelines.runner --input input_data/ --no-viz

# Choose output formats (default: html png)
python3 -m pipelines.runner --input input_data/ --viz-formats html pdf
```

### Output Location

Visualizations are saved to a `viz/` subdirectory in the output folder:

```
output/
├── user_pairs.parquet          # Detection results
└── viz/
    ├── histogram.html          # Interactive similarity distribution
    ├── histogram.png           # Static version (paper-ready)
    ├── network_graph.html      # Interactive coordination network
    ├── network_graph.png       # Static version
    ├── embedding_space.html    # Interactive t-SNE/UMAP plot
    └── embedding_space.png     # Static version
```

### Available Visualizations

| Visualization | Description | When Generated |
|--------------|-------------|----------------|
| **Similarity Histogram** | Distribution of similarity scores and match counts. Helps tune thresholds. | When `user_pairs.parquet` exists |
| **Network Graph** | User coordination network. Nodes = users, edges = shared similar images. | When `user_pairs.parquet` exists |
| **Embedding Space** | 2D t-SNE/UMAP projection of image embeddings, colored by cluster. | When embeddings exist |
| **Image Pairs** | Side-by-side grid of top matched image pairs with similarity scores. | When `image_pairs.parquet` + source images exist |

### Visualization Dependencies

Install visualization dependencies:

```bash
pip install matplotlib plotly pyvis networkx scikit-learn pillow
```

The visualizers gracefully degrade if dependencies are missing (logs a warning and continues with the pipeline).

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
