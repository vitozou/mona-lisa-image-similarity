# Direct Pairwise Detection Pipeline

> **Minimal architecture: Output user pairs directly (no graph, no clustering)**

---

## Overview

This is the simplest possible pipeline. It skips graph construction and community detection entirely, directly outputting user pairs that share similar images. This baseline tests whether the graph + clustering layers in Co-Image add value.

**Key Difference from Co-Image:** No graph, no clustering. Just: "User A and User B share X similar images."

---

## Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    LAYER 1: EMBEDDINGS                        │
│  (Reuse from Co-Image)                                       │
│  Images → CLIP/DINOv2 → 768-dim vectors                      │
│  Output: embeddings.npy + metadata.parquet                   │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 2: SIMILARITY SEARCH                    │
│  (Reuse from Co-Image)                                       │
│  Embeddings → FAISS → Similar image pairs                    │
│  Output: image_matches.parquet                               │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│              LAYER 3: DIRECT PAIR EXTRACTION                  │
│  Image matches → User pairs with evidence                    │
│  Aggregate: count matches, average similarity                │
│  Filter: min matches, min similarity                         │
│  Output: coordinated_pairs.parquet                           │
└──────────────────────────────────────────────────────────────┘

                    ┌─────────────────────┐
                    │   NO LAYER 4        │
                    │   (No clustering)   │
                    └─────────────────────┘
```

---

## Components to Compare (Ablations)

### Layer 1: Embeddings

Reuse from Co-Image:
- CLIP ViT-L/14 (baseline)
- DINOv2 ViT-L/14 (ablation)

### Layer 2: Similarity Search

Reuse from Co-Image:
- FAISS FlatIP / IVF / HNSW
- Similarity threshold: 0.80, 0.85, 0.90, 0.95
- Time window: 6h, 24h, 48h, 7d, None

### Layer 3: Direct Pair Extraction

| Component | Options | Description |
|-----------|---------|-------------|
| **Minimum Shared Images** | 1, 2, 3, 5 | Min images two users must share |
| **Minimum Average Similarity** | 0.85, 0.90, 0.95 | Min average similarity across matches |
| **Ranking Method** | count, avg_sim, max_sim | How to rank user pairs |

---

## Directory Structure

```
DIRECT_PAIRWISE/
├── README.md                    # This file
├── requirements.txt             # Dependencies
├── pair_extraction/             # Layer 3: Extract user pairs
│   ├── __init__.py
│   ├── extractor.py             # Aggregate image matches to user pairs
│   └── cli.py                   # CLI for extraction
├── input/                       # Input data
└── output/                      # Pipeline outputs
    └── coordinated_pairs/       # Final output
```

---

## Implementation Details

### Layer 3: Direct Pair Extraction

```python
import pandas as pd
import numpy as np

class DirectPairExtractor:
    """Extract coordinated user pairs directly from image matches."""

    def __init__(self, min_shared_images=2, min_avg_similarity=0.90):
        """
        Args:
            min_shared_images: Minimum number of similar images to flag pair
            min_avg_similarity: Minimum average similarity across matches
        """
        self.min_shared = min_shared_images
        self.min_avg_sim = min_avg_similarity

    def extract_pairs(self, image_matches_df):
        """
        Convert image matches to user pairs.

        Args:
            image_matches_df: DataFrame with columns:
                - image_a, image_b: matched image IDs
                - user_a, user_b: users who posted the images
                - similarity: cosine similarity score
                - time_diff: time between posts (optional)

        Returns:
            DataFrame of user pairs with aggregated evidence
        """
        # Filter out same-user matches
        matches = image_matches_df[
            image_matches_df['user_a'] != image_matches_df['user_b']
        ].copy()

        # Normalize user pair order (so A-B and B-A are the same)
        matches['user_pair'] = matches.apply(
            lambda r: tuple(sorted([r['user_a'], r['user_b']])),
            axis=1
        )

        # Aggregate by user pair
        aggregated = matches.groupby('user_pair').agg({
            'similarity': ['count', 'mean', 'max', 'min', 'std'],
            'image_a': list,
            'image_b': list,
            'time_diff': ['mean', 'min', 'max'] if 'time_diff' in matches.columns else []
        })

        # Flatten column names
        aggregated.columns = [
            'match_count', 'avg_similarity', 'max_similarity',
            'min_similarity', 'std_similarity',
            'images_a', 'images_b',
            'avg_time_diff', 'min_time_diff', 'max_time_diff'
        ][:len(aggregated.columns)]

        aggregated = aggregated.reset_index()

        # Split user_pair back to user_a, user_b
        aggregated['user_a'] = aggregated['user_pair'].apply(lambda x: x[0])
        aggregated['user_b'] = aggregated['user_pair'].apply(lambda x: x[1])
        aggregated = aggregated.drop('user_pair', axis=1)

        # Apply filters
        filtered = aggregated[
            (aggregated['match_count'] >= self.min_shared) &
            (aggregated['avg_similarity'] >= self.min_avg_sim)
        ]

        # Sort by match count (most suspicious first)
        filtered = filtered.sort_values('match_count', ascending=False)

        return filtered

    def format_evidence(self, pair_row):
        """Format evidence for a single user pair."""
        return {
            'user_a': pair_row['user_a'],
            'user_b': pair_row['user_b'],
            'match_count': pair_row['match_count'],
            'avg_similarity': round(pair_row['avg_similarity'], 4),
            'max_similarity': round(pair_row['max_similarity'], 4),
            'matched_images': list(zip(pair_row['images_a'], pair_row['images_b']))
        }

    def export_for_investigation(self, pairs_df, output_path):
        """Export pairs in investigation-friendly format."""
        evidence = [self.format_evidence(row) for _, row in pairs_df.iterrows()]

        import json
        with open(output_path, 'w') as f:
            json.dump(evidence, f, indent=2)
```

### Ranking and Scoring

```python
class PairRanker:
    """Rank user pairs by coordination likelihood."""

    def __init__(self, method='combined'):
        """
        Args:
            method: 'count', 'avg_sim', 'max_sim', or 'combined'
        """
        self.method = method

    def compute_score(self, pairs_df):
        """Add coordination score to pairs."""
        df = pairs_df.copy()

        if self.method == 'count':
            df['score'] = df['match_count']

        elif self.method == 'avg_sim':
            df['score'] = df['avg_similarity']

        elif self.method == 'max_sim':
            df['score'] = df['max_similarity']

        elif self.method == 'combined':
            # Normalize count to [0, 1]
            max_count = df['match_count'].max()
            norm_count = df['match_count'] / max_count if max_count > 0 else 0

            # Combined score: weighted average
            df['score'] = 0.6 * norm_count + 0.4 * df['avg_similarity']

        return df.sort_values('score', ascending=False)
```

---

## Usage

### Step 1: Generate Embeddings (Reuse Co-Image)

```bash
python -m CO-IMAGE.embeddings.cli \
  --encoder clip \
  --input input/images/ \
  --output output/embeddings/
```

### Step 2: Similarity Search (Reuse Co-Image)

```bash
python -m CO-IMAGE.similarity_search.FAISS_FlatIP.cli \
  --embeddings ../CO-IMAGE/output/embeddings/ \
  --output output/matches/ \
  --threshold 0.90 \
  --time-window 48
```

### Step 3: Extract User Pairs

```bash
python -m pair_extraction.cli \
  --matches output/matches/image_matches.parquet \
  --output output/coordinated_pairs/ \
  --min-shared-images 2 \
  --min-avg-similarity 0.90
```

---

## Output Format

### coordinated_pairs.parquet

| Column | Type | Description |
|--------|------|-------------|
| user_a | str | First user ID |
| user_b | str | Second user ID |
| match_count | int | Number of similar images shared |
| avg_similarity | float | Average similarity across matches |
| max_similarity | float | Highest similarity match |
| images_a | list | Image IDs from user_a |
| images_b | list | Matching image IDs from user_b |
| score | float | Coordination score (for ranking) |

### coordinated_pairs.json (Investigation Format)

```json
[
  {
    "user_a": "12345",
    "user_b": "67890",
    "match_count": 5,
    "avg_similarity": 0.94,
    "max_similarity": 0.98,
    "matched_images": [
      ["img_001", "img_042"],
      ["img_023", "img_089"],
      ["img_045", "img_102"]
    ]
  }
]
```

---

## Comparison with Co-Image

| Aspect | Co-Image | Direct Pairwise |
|--------|----------|-----------------|
| **Graph construction** | Yes | **No** |
| **Clustering** | Yes (Leiden/Louvain) | **No** |
| **Output** | User communities | User pairs |
| **Transitivity** | Yes (A-B, B-C → same community) | **No** |
| **Complexity** | Higher | Lower |
| **Interpretability** | Communities to investigate | Direct pairs to investigate |

---

## What Direct Pairwise Lacks

### 1. No Transitivity
```
Co-Image:        A ↔ B, B ↔ C  →  {A, B, C} in same cluster
Direct Pairwise: A ↔ B, B ↔ C  →  Two separate pairs, no A-C connection
```

### 2. No Community Structure
- Co-Image: "Here are 5 communities of coordinated users"
- Direct Pairwise: "Here are 500 user pairs" (harder to prioritize)

### 3. No Network Insights
- Co-Image: Can identify hub users, bridges, cliques
- Direct Pairwise: All pairs are equal

### 4. Scalability Concern
- With N users, output could be O(N²) pairs
- Communities are more compact

---

## Expected Results

### Hypothesis

Direct Pairwise will:
- **Higher precision per pair:** Each flagged pair has direct evidence
- **Lower recall for campaigns:** Misses users connected transitively
- **Harder to investigate:** Many pairs vs few communities
- **Faster:** No graph/clustering overhead

### What This Comparison Proves

If Direct Pairwise performs similarly to Co-Image:
- Graph + clustering may be unnecessary overhead

If Co-Image outperforms Direct Pairwise:
- Community detection adds real value
- Transitive relationships matter for coordination detection

---

## Ablation Experiments

### Experiment 1: Minimum Shared Images
```bash
for MIN in 1 2 3 5; do
  python -m pair_extraction.cli --min-shared-images $MIN --output output/pairs_min${MIN}/
done
```

### Experiment 2: Minimum Average Similarity
```bash
for SIM in 0.85 0.90 0.95; do
  python -m pair_extraction.cli --min-avg-similarity $SIM --output output/pairs_sim${SIM}/
done
```

### Experiment 3: Compare to Co-Image Clusters
```bash
# Run both pipelines, then compare:
# - How many Direct Pairwise pairs are within Co-Image clusters?
# - How many Co-Image cluster members are missed by Direct Pairwise?
python compare_pipelines.py \
  --direct-pairs output/coordinated_pairs/ \
  --coimage-clusters ../CO-IMAGE/output/clusters/
```

---

## Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
```

Minimal dependencies since this pipeline is simple.

---

## Implementation Status

| Component | Status | Priority |
|-----------|--------|----------|
| pair_extraction/extractor.py | Not Started | High |
| pair_extraction/cli.py | Not Started | High |
| Ranking module | Not Started | Medium |
| Comparison scripts | Not Started | Medium |

---

## Related Documentation

- [Co-Image Pipeline](../CO-IMAGE/README.md) — Full pipeline with graph + clustering
- [Main Project README](../README.md) — Research overview
