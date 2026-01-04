# Exact Hash Pipeline

> **Trivial baseline: Only detect byte-identical images using cryptographic hashes**

---

## Overview

This is the simplest possible baseline. It uses cryptographic hashes (MD5/SHA256) to find byte-identical image copies. Any modification to an image—even a single pixel change—will result in a completely different hash.

**Key Difference from Co-Image:** Zero tolerance for any image modification. Only catches exact copies.

---

## Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                LAYER 1: CRYPTOGRAPHIC HASHING                 │
│  Images → MD5/SHA256 → 128/256-bit hash                      │
│  Output: hashes.parquet (image_id, user_id, hash, timestamp) │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                   LAYER 2: EXACT MATCHING                     │
│  Group images by identical hash                              │
│  Images with same hash = byte-identical copies               │
│  Output: matches.parquet (hash, image_ids[], user_ids[])     │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 LAYER 3: GRAPH CONSTRUCTION                   │
│  (Reuse from Co-Image)                                       │
│  Users sharing identical images → edges                      │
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

### Layer 1: Cryptographic Hashing

| Component | Options | Description |
|-----------|---------|-------------|
| **Hash Algorithm** | MD5, SHA256 | Different hash functions |

**Algorithm Comparison:**

| Algorithm | Output Size | Speed | Security |
|-----------|-------------|-------|----------|
| **MD5** | 128-bit (32 hex chars) | Faster | Collision-vulnerable (fine for our use) |
| **SHA256** | 256-bit (64 hex chars) | Slower | Cryptographically secure |

*Note: For duplicate detection, MD5 is sufficient. We don't need cryptographic security.*

### Layer 2: Exact Matching

| Component | Options | Description |
|-----------|---------|-------------|
| **Time Window** | 6h, 24h, 48h, 7d, None | Filter by posting time |
| **Minimum Copies** | 2, 3, 5 | Min copies of an image to consider |

### Layer 3 & 4: Graph + Clustering

Reuse Co-Image components:
- Edge Aggregation: count (most meaningful for exact matches)
- Minimum Matches: ≥1, ≥2, ≥3
- Clustering: Leiden, Louvain

---

## Directory Structure

```
EXACT_HASH/
├── README.md                    # This file
├── requirements.txt             # Dependencies (minimal)
├── hashing/                     # Layer 1: Hash computation
│   ├── __init__.py
│   ├── hasher.py                # MD5/SHA256 implementations
│   └── cli.py                   # CLI for batch hashing
├── matching/                    # Layer 2: Exact matching
│   ├── __init__.py
│   ├── matcher.py               # Group by identical hash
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

### Layer 1: Cryptographic Hash Computation

```python
import hashlib
from pathlib import Path
import pandas as pd

class CryptoHasher:
    """Compute cryptographic hashes for images."""

    ALGORITHMS = {
        'md5': hashlib.md5,
        'sha256': hashlib.sha256
    }

    def __init__(self, algorithm='md5'):
        """
        Args:
            algorithm: 'md5' or 'sha256'
        """
        self.algorithm = algorithm
        self.hash_func = self.ALGORITHMS[algorithm]

    def compute_hash(self, image_path):
        """Compute hash of file contents."""
        hasher = self.hash_func()
        with open(image_path, 'rb') as f:
            # Read in chunks for large files
            for chunk in iter(lambda: f.read(8192), b''):
                hasher.update(chunk)
        return hasher.hexdigest()

    def batch_hash(self, metadata_df):
        """
        Compute hashes for all images.

        Args:
            metadata_df: DataFrame with image_id, user_id, timestamp, image_path

        Returns:
            DataFrame with columns: image_id, user_id, timestamp, hash
        """
        results = []
        for _, row in metadata_df.iterrows():
            try:
                file_hash = self.compute_hash(row['image_path'])
                results.append({
                    'image_id': row['image_id'],
                    'user_id': row['user_id'],
                    'timestamp': row['timestamp'],
                    'image_path': row['image_path'],
                    'hash': file_hash
                })
            except Exception as e:
                print(f"Error hashing {row['image_path']}: {e}")

        return pd.DataFrame(results)
```

### Layer 2: Exact Matching

```python
import pandas as pd
from datetime import timedelta
from itertools import combinations

class ExactMatcher:
    """Find byte-identical images by hash grouping."""

    def __init__(self, time_window_hours=48, min_copies=2):
        """
        Args:
            time_window_hours: Maximum time difference (None for no filter)
            min_copies: Minimum copies of an image to consider
        """
        self.time_window = timedelta(hours=time_window_hours) if time_window_hours else None
        self.min_copies = min_copies

    def find_duplicates(self, hashes_df):
        """
        Group images by identical hash.

        Returns:
            DataFrame with hash, image_ids, user_ids, timestamps
        """
        # Group by hash
        groups = hashes_df.groupby('hash').agg({
            'image_id': list,
            'user_id': list,
            'timestamp': list,
            'image_path': 'first'  # Keep one path as reference
        }).reset_index()

        # Filter by minimum copies
        groups['copy_count'] = groups['image_id'].apply(len)
        groups = groups[groups['copy_count'] >= self.min_copies]

        return groups

    def to_pairwise_matches(self, duplicate_groups_df):
        """
        Convert duplicate groups to pairwise matches format.
        Compatible with Co-Image graph construction.

        Returns:
            DataFrame with image_a, image_b, user_a, user_b, similarity=1.0, time_diff
        """
        matches = []

        for _, group in duplicate_groups_df.iterrows():
            images = group['image_id']
            users = group['user_id']
            timestamps = group['timestamp']

            # Generate all pairs within this duplicate group
            for i, j in combinations(range(len(images)), 2):
                # Skip same user
                if users[i] == users[j]:
                    continue

                time_diff = abs(timestamps[i] - timestamps[j])

                # Apply time window filter
                if self.time_window and time_diff > self.time_window:
                    continue

                matches.append({
                    'image_a': images[i],
                    'image_b': images[j],
                    'user_a': users[i],
                    'user_b': users[j],
                    'similarity': 1.0,  # Exact match = perfect similarity
                    'time_diff_seconds': time_diff.total_seconds(),
                    'hash': group['hash']
                })

        return pd.DataFrame(matches)

    def get_stats(self, duplicate_groups_df):
        """Get statistics about duplicates."""
        total_groups = len(duplicate_groups_df)
        total_copies = duplicate_groups_df['copy_count'].sum()
        unique_users = set()
        for users in duplicate_groups_df['user_id']:
            unique_users.update(users)

        return {
            'duplicate_image_groups': total_groups,
            'total_duplicate_copies': total_copies,
            'users_with_duplicates': len(unique_users),
            'avg_copies_per_image': duplicate_groups_df['copy_count'].mean(),
            'max_copies_single_image': duplicate_groups_df['copy_count'].max()
        }
```

---

## Usage

### Step 1: Compute Hashes

```bash
python -m hashing.cli \
  --input input/images/ \
  --metadata input/metadata.parquet \
  --output output/hashes/hashes.parquet \
  --algorithm md5
```

### Step 2: Find Exact Matches

```bash
python -m matching.cli \
  --hashes output/hashes/hashes.parquet \
  --output output/matches/matches.parquet \
  --time-window 48 \
  --min-copies 2
```

### Step 3: Build Graph (Reuse Co-Image)

```bash
python -m CO-IMAGE.graphs.cli \
  --matches output/matches/matches.parquet \
  --output output/graphs/ \
  --aggregation count \
  --min-matches 1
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

## What Exact Hash Detects vs Misses

### Detects (similarity = 1.0)
- Exact file reposts (downloaded and re-uploaded)
- Bot networks distributing identical files
- Copy-paste coordination with no modification

### Misses (any of these break matching)
- Resized images
- Cropped images
- Compressed/recompressed images (JPEG quality change)
- Screenshots of images
- Any pixel modification
- Images saved in different formats (PNG → JPG)
- Images with different metadata (EXIF stripped)
- Watermarked versions
- Filtered/edited versions

---

## Comparison with Other Pipelines

| Aspect | Co-Image | Perceptual Hash | Exact Hash |
|--------|----------|-----------------|------------|
| **Representation** | 768-dim vectors | 64-bit hash | 128-bit hash |
| **Similarity** | Cosine (continuous) | Hamming (discrete) | Exact (binary) |
| **Near-duplicates** | Yes | Yes | **No** |
| **Modified images** | Yes | Partial | **No** |
| **False positives** | Possible | Possible | **Zero** |
| **False negatives** | Low | Medium | **High** |
| **Speed** | Slow (GPU) | Fast | **Very fast** |

---

## Expected Results

### Hypothesis

Exact Hash will:
- **Zero false positives:** Every match is genuinely identical
- **Very high false negatives:** Misses any modified image
- **Fast:** Hash computation and lookup are O(n)
- **Catch only trivial coordination:** Bot networks, lazy copy-paste

### Estimated Performance

Based on typical coordination patterns:
- **Expected recall:** 5-20% of Co-Image matches (most coordination involves modification)
- **Expected precision:** ~100% (no false positives possible)

### What This Baseline Proves

Exact Hash establishes a **lower bound** on coordination detection:
- Any matches found are "free" — guaranteed coordination signals
- Comparison shows how much Co-Image catches beyond trivial cases

If Co-Image only slightly outperforms Exact Hash:
- Coordination in dataset is mostly exact copies
- May not need complex embeddings

If Co-Image significantly outperforms Exact Hash:
- Sophisticated coordination with image modification is common
- Justifies embedding-based approach

---

## Ablation Experiments

### Experiment 1: Hash Algorithm (minimal difference expected)
```bash
for ALG in md5 sha256; do
  python -m hashing.cli --algorithm $ALG --output output/hashes_${ALG}/
done
```

### Experiment 2: Time Window
```bash
for WINDOW in 6 24 48 168; do
  python -m matching.cli --time-window $WINDOW --output output/matches_w${WINDOW}h/
done
```

### Experiment 3: Compare to Co-Image
```bash
# Key experiment: What fraction of Co-Image matches are exact?
python compare_to_coimage.py \
  --exact-matches output/matches/matches.parquet \
  --coimage-matches ../CO-IMAGE/output/similarity/matches.parquet \
  --output analysis/exact_vs_coimage.json
```

---

## Dependencies

```
pandas>=1.3.0
```

Minimal dependencies — only uses Python standard library for hashing.

---

## Implementation Status

| Component | Status | Priority |
|-----------|--------|----------|
| hashing/hasher.py | Not Started | High |
| hashing/cli.py | Not Started | High |
| matching/matcher.py | Not Started | High |
| matching/cli.py | Not Started | High |
| Comparison scripts | Not Started | Medium |

---

## Related Documentation

- [Co-Image Pipeline](../CO-IMAGE/README.md) — Main pipeline (embedding-based)
- [Perceptual Hash Pipeline](../PERCEPTUAL_HASH/README.md) — Middle ground (perceptual hashing)
- [Main Project README](../README.md) — Research overview
