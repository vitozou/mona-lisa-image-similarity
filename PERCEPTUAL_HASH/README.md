# Perceptual Hash Pipeline

> **Industry baseline for coordination detection using perceptual hashing (no deep learning)**

---

## Overview

This pipeline detects coordinated campaigns using traditional perceptual hashing instead of deep learning embeddings. It serves as an industry-standard baseline to demonstrate whether the complexity of neural network embeddings (Co-Image) provides meaningful improvements.

**Key Difference from Co-Image:** Replaces 768-dimensional learned embeddings with 64-128 bit perceptual hashes.

---

## Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  LAYER 1: PERCEPTUAL HASHING                  │
│  Images → pHash/dHash/aHash → 64-128 bit binary hash         │
│  Output: hashes.parquet (image_id, user_id, hash, timestamp) │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 2: HAMMING DISTANCE MATCHING            │
│  Compare hashes → Hamming distance ≤ threshold               │
│  Filter by time window (same as Co-Image)                    │
│  Output: matches.parquet (image_a, image_b, distance, sim)   │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 3: GRAPH CONSTRUCTION                   │
│  (Reuse from Co-Image)                                       │
│  Image matches → User-user edges                             │
│  Output: user_graph.graphml                                  │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                    LAYER 4: CLUSTERING                        │
│  (Reuse from Co-Image)                                       │
│  User graph → Community detection                            │
│  Output: clusters.json                                       │
└──────────────────────────────────────────────────────────────┘
```

---

## Components to Compare (Ablations)

### Layer 1: Perceptual Hashing

| Component | Options | Description |
|-----------|---------|-------------|
| **Hash Algorithm** | pHash, dHash, aHash | Different hashing methods |
| **Hash Size** | 8, 16 (bits = size²) | 64-bit vs 256-bit hashes |

**Hash Algorithm Details:**

| Algorithm | Method | Bits | Best For |
|-----------|--------|------|----------|
| **pHash** | DCT-based frequency analysis | 64 | Resizing, minor edits |
| **dHash** | Horizontal gradient direction | 64 | Brightness/contrast changes |
| **aHash** | Average pixel comparison | 64 | Simple, least robust |

### Layer 2: Hamming Distance Matching

| Component | Options | Description |
|-----------|---------|-------------|
| **Hamming Threshold** | ≤5, ≤10, ≤15 bits | Max bit differences allowed |
| **Time Window** | 6h, 24h, 48h, 7d, None | Same as Co-Image |

**Threshold Interpretation (for 64-bit hash):**
- 0 bits different → Identical images
- 1-5 bits → Near-duplicates (compression artifacts)
- 6-10 bits → Similar images (minor edits)
- 11-15 bits → Possibly related
- >15 bits → Likely different images

### Layer 3 & 4: Graph + Clustering

Reuse Co-Image components directly:
- Edge Aggregation: count, average, top_k_avg, max
- Minimum Matches: ≥1, ≥2, ≥3
- Clustering Algorithm: Leiden, Louvain, Label Propagation
- Resolution: 0.5 - 2.0

---

## Directory Structure

```
PERCEPTUAL_HASH/
├── README.md                    # This file
├── requirements.txt             # Dependencies
├── hashing/                     # Layer 1: Hash computation
│   ├── __init__.py
│   ├── hasher.py                # pHash, dHash, aHash implementations
│   └── cli.py                   # CLI for batch hashing
├── matching/                    # Layer 2: Hamming distance matching
│   ├── __init__.py
│   ├── matcher.py               # Find similar hashes
│   └── cli.py                   # CLI for matching
├── input/                       # Input images
└── output/                      # Pipeline outputs
    ├── hashes/                  # Layer 1 output
    ├── matches/                 # Layer 2 output
    ├── graphs/                  # Layer 3 output (reuse Co-Image)
    └── clusters/                # Layer 4 output (reuse Co-Image)
```

---

## Implementation Details

### Layer 1: Hash Computation

```python
import imagehash
from PIL import Image
import pandas as pd

class PerceptualHasher:
    """Compute perceptual hashes for images."""

    ALGORITHMS = {
        'phash': imagehash.phash,      # DCT-based
        'dhash': imagehash.dhash,      # Gradient-based
        'ahash': imagehash.average_hash # Average-based
    }

    def __init__(self, algorithm='phash', hash_size=8):
        """
        Args:
            algorithm: 'phash', 'dhash', or 'ahash'
            hash_size: 8 → 64-bit, 16 → 256-bit
        """
        self.algorithm = algorithm
        self.hash_size = hash_size
        self.hash_func = self.ALGORITHMS[algorithm]

    def compute_hash(self, image_path):
        """Compute hash for a single image."""
        img = Image.open(image_path)
        return self.hash_func(img, hash_size=self.hash_size)

    def hash_to_binary(self, hash_obj):
        """Convert hash to binary string for storage."""
        return str(hash_obj)

    def batch_hash(self, image_paths, metadata_df):
        """
        Compute hashes for all images.

        Args:
            image_paths: List of image file paths
            metadata_df: DataFrame with image_id, user_id, timestamp

        Returns:
            DataFrame with columns: image_id, user_id, timestamp, hash
        """
        results = []
        for idx, row in metadata_df.iterrows():
            try:
                hash_obj = self.compute_hash(row['image_path'])
                results.append({
                    'image_id': row['image_id'],
                    'user_id': row['user_id'],
                    'timestamp': row['timestamp'],
                    'hash': self.hash_to_binary(hash_obj),
                    'hash_int': int(str(hash_obj), 16)  # For fast comparison
                })
            except Exception as e:
                print(f"Error hashing {row['image_path']}: {e}")

        return pd.DataFrame(results)
```

### Layer 2: Hamming Distance Matching

```python
import numpy as np
from itertools import combinations
from datetime import timedelta

class HammingMatcher:
    """Find similar images using Hamming distance on hashes."""

    def __init__(self, threshold_bits=10, time_window_hours=48, hash_bits=64):
        """
        Args:
            threshold_bits: Maximum Hamming distance to consider a match
            time_window_hours: Maximum time difference (None for no filter)
            hash_bits: Number of bits in hash (64 or 256)
        """
        self.threshold_bits = threshold_bits
        self.time_window = timedelta(hours=time_window_hours) if time_window_hours else None
        self.hash_bits = hash_bits

    def hamming_distance(self, hash1_int, hash2_int):
        """Compute Hamming distance between two hash integers."""
        xor = hash1_int ^ hash2_int
        return bin(xor).count('1')

    def distance_to_similarity(self, distance):
        """Convert Hamming distance to similarity score [0, 1]."""
        return 1.0 - (distance / self.hash_bits)

    def find_matches(self, hashes_df):
        """
        Find all matching image pairs.

        Args:
            hashes_df: DataFrame with image_id, user_id, timestamp, hash_int

        Returns:
            DataFrame with image_a, image_b, user_a, user_b, distance, similarity, time_diff
        """
        matches = []
        records = hashes_df.to_dict('records')
        n = len(records)

        for i in range(n):
            for j in range(i + 1, n):
                rec_a, rec_b = records[i], records[j]

                # Skip same user
                if rec_a['user_id'] == rec_b['user_id']:
                    continue

                # Check time window
                if self.time_window:
                    time_diff = abs(rec_a['timestamp'] - rec_b['timestamp'])
                    if time_diff > self.time_window:
                        continue
                else:
                    time_diff = abs(rec_a['timestamp'] - rec_b['timestamp'])

                # Compute Hamming distance
                distance = self.hamming_distance(rec_a['hash_int'], rec_b['hash_int'])

                if distance <= self.threshold_bits:
                    matches.append({
                        'image_a': rec_a['image_id'],
                        'image_b': rec_b['image_id'],
                        'user_a': rec_a['user_id'],
                        'user_b': rec_b['user_id'],
                        'hamming_distance': distance,
                        'similarity': self.distance_to_similarity(distance),
                        'time_diff_seconds': time_diff.total_seconds()
                    })

        return pd.DataFrame(matches)
```

### Optimized Matching (for large datasets)

```python
from collections import defaultdict

class OptimizedHammingMatcher:
    """
    Optimized matcher using hash bucketing.
    For large datasets, brute-force O(n²) is too slow.
    """

    def __init__(self, threshold_bits=10, hash_bits=64):
        self.threshold_bits = threshold_bits
        self.hash_bits = hash_bits

    def build_buckets(self, hashes_df, num_bands=4):
        """
        Build LSH-style buckets for approximate matching.
        Split hash into bands; images in same bucket are candidates.
        """
        band_size = self.hash_bits // num_bands
        buckets = [defaultdict(list) for _ in range(num_bands)]

        for idx, row in hashes_df.iterrows():
            hash_int = row['hash_int']
            for band_idx in range(num_bands):
                # Extract band bits
                shift = band_idx * band_size
                mask = (1 << band_size) - 1
                band_hash = (hash_int >> shift) & mask
                buckets[band_idx][band_hash].append(idx)

        return buckets

    def find_candidates(self, hashes_df, buckets):
        """Find candidate pairs from buckets."""
        candidates = set()
        for band_buckets in buckets:
            for bucket in band_buckets.values():
                if len(bucket) > 1:
                    for i, idx_a in enumerate(bucket):
                        for idx_b in bucket[i+1:]:
                            candidates.add((min(idx_a, idx_b), max(idx_a, idx_b)))
        return candidates
```

---

## Usage

### Step 1: Compute Hashes

```bash
python -m hashing.cli \
  --input input/images/ \
  --metadata input/metadata.parquet \
  --output output/hashes/hashes.parquet \
  --algorithm phash \
  --hash-size 8
```

### Step 2: Find Matches

```bash
python -m matching.cli \
  --hashes output/hashes/hashes.parquet \
  --output output/matches/matches.parquet \
  --threshold 10 \
  --time-window 48
```

### Step 3: Build Graph (Reuse Co-Image)

```bash
python -m CO-IMAGE.graphs.cli \
  --matches output/matches/matches.parquet \
  --output output/graphs/ \
  --aggregation count \
  --min-matches 2
```

### Step 4: Cluster (Reuse Co-Image)

```bash
python -m CO-IMAGE.clustering.cli \
  --graph output/graphs/user_graph.graphml \
  --output output/clusters/ \
  --algorithm leiden \
  --resolution 1.0
```

---

## Comparison with Co-Image

| Aspect | Co-Image | Perceptual Hash |
|--------|----------|-----------------|
| **Representation** | 768-dim float vectors | 64-bit binary hash |
| **Storage per image** | ~3 KB | 8 bytes |
| **Computation** | GPU (slow) | CPU (fast) |
| **Similarity metric** | Cosine similarity | Hamming distance |
| **Near-duplicates** | Excellent | Good |
| **Semantic similarity** | Good | Poor |
| **Robustness to crops** | Good | Poor |
| **Robustness to filters** | Good | Moderate |

---

## Expected Results

### Hypothesis

Perceptual hashing will:
- **Higher precision:** Matches are reliable near-duplicates
- **Lower recall:** Misses cropped, filtered, or semantically similar images
- **Faster:** No GPU needed, simple computation
- **Sufficient for obvious coordination:** Bot networks reposting identical/near-identical images

### What This Baseline Proves

If Perceptual Hash performs similarly to Co-Image:
- Deep learning embeddings may be unnecessary overhead

If Co-Image significantly outperforms Perceptual Hash:
- Justifies the complexity of learned embeddings
- Shows value of capturing semantic and robust visual features

---

## Ablation Experiments

### Experiment 1: Hash Algorithm Comparison
```bash
for ALG in phash dhash ahash; do
  python -m hashing.cli --algorithm $ALG --output output/hashes_${ALG}/
  python -m matching.cli --hashes output/hashes_${ALG}/ --output output/matches_${ALG}/
  # ... continue pipeline
done
```

### Experiment 2: Threshold Sweep
```bash
for THRESH in 5 10 15; do
  python -m matching.cli --threshold $THRESH --output output/matches_t${THRESH}/
  # ... continue pipeline
done
```

---

## Dependencies

```
imagehash>=4.3.0
Pillow>=9.0.0
numpy>=1.21.0
pandas>=1.3.0
```

Install:
```bash
pip install -r requirements.txt
```

---

## Implementation Status

| Component | Status | Priority |
|-----------|--------|----------|
| hashing/hasher.py | Not Started | High |
| hashing/cli.py | Not Started | High |
| matching/matcher.py | Not Started | High |
| matching/cli.py | Not Started | High |
| Optimized matcher (LSH) | Not Started | Medium |
| Ablation scripts | Not Started | Medium |

---

## References

- [imagehash library](https://github.com/JohannesBuchner/imagehash)
- [Perceptual Hashing (Wikipedia)](https://en.wikipedia.org/wiki/Perceptual_hashing)
- [pHash algorithm](https://www.phash.org/)

---

## Related Documentation

- [Co-Image Pipeline](../CO-IMAGE/README.md) — Main pipeline (baseline for comparison)
- [Main Project README](../README.md) — Research overview
