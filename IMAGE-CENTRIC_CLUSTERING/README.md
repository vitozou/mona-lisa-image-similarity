# Image-Centric Clustering Pipeline

> **Alternative architecture: Cluster images first, then map users to clusters**

---

## Overview

This pipeline inverts the Co-Image architecture. Instead of building a user graph and clustering users, it clusters images directly in embedding space and then identifies users who appear in the same image clusters.

**Key Difference from Co-Image:** Clusters images first (image-centric), then derives user relationships. Co-Image builds user relationships first (user-centric), then clusters users.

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
│                 LAYER 2: IMAGE CLUSTERING                     │
│  Embeddings → K-Means / HDBSCAN / DBSCAN                     │
│  Groups visually similar images into clusters                │
│  Output: image_clusters.parquet (image_id, cluster_id)       │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                   LAYER 3: USER MAPPING                       │
│  Map users to the image clusters they appear in              │
│  Count how many images each user has per cluster             │
│  Output: user_cluster_matrix.parquet                         │
└───────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│               LAYER 4: COORDINATION DETECTION                 │
│  Find users who share multiple image clusters                │
│  Users sharing ≥N clusters are potentially coordinated       │
│  Output: coordinated_users.json                              │
└──────────────────────────────────────────────────────────────┘
```

---

## Components to Compare (Ablations)

### Layer 1: Embeddings

Reuse from Co-Image:
- CLIP ViT-L/14 (baseline)
- DINOv2 ViT-L/14 (ablation)

### Layer 2: Image Clustering

| Component | Options | Description |
|-----------|---------|-------------|
| **Clustering Algorithm** | K-Means, HDBSCAN, DBSCAN | Different clustering approaches |
| **Number of Clusters (K)** | 50, 100, 200, 500 | For K-Means only |
| **Min Cluster Size** | 3, 5, 10, 20 | For HDBSCAN only |
| **Epsilon** | 0.1, 0.2, 0.3 | For DBSCAN only |

**Algorithm Comparison:**

| Algorithm | Pros | Cons |
|-----------|------|------|
| **K-Means** | Fast, predictable cluster count | Must choose K, spherical clusters only |
| **HDBSCAN** | Automatic K, finds noise points | Slower, sensitive to min_cluster_size |
| **DBSCAN** | Finds arbitrary shapes | Sensitive to epsilon, struggles with varying density |

### Layer 3: User Mapping

| Component | Options | Description |
|-----------|---------|-------------|
| **Minimum Images per Cluster** | 1, 2, 3 | Min images a user needs in a cluster to count |

### Layer 4: Coordination Detection

| Component | Options | Description |
|-----------|---------|-------------|
| **Shared Clusters Threshold** | ≥2, ≥3, ≥5 | Min clusters two users must share |
| **Time Window** | 6h, 24h, 48h, 7d, None | Filter by posting time (optional) |

---

## Directory Structure

```
IMAGE-CENTRIC_CLUSTERING/
├── README.md                    # This file
├── requirements.txt             # Dependencies
├── image_clustering/            # Layer 2: Cluster images
│   ├── __init__.py
│   ├── clusterer.py             # K-Means, HDBSCAN, DBSCAN
│   └── cli.py                   # CLI for clustering
├── user_mapping/                # Layer 3: Map users to clusters
│   ├── __init__.py
│   ├── mapper.py                # User-cluster matrix
│   └── cli.py                   # CLI for mapping
├── coordination/                # Layer 4: Find coordinated users
│   ├── __init__.py
│   ├── detector.py              # Shared cluster detection
│   └── cli.py                   # CLI for detection
├── input/                       # Input data
└── output/                      # Pipeline outputs
    ├── image_clusters/          # Layer 2 output
    ├── user_mapping/            # Layer 3 output
    └── coordinated_users/       # Layer 4 output
```

---

## Implementation Details

### Layer 2: Image Clustering

```python
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
import hdbscan

class ImageClusterer:
    """Cluster images directly in embedding space."""

    def __init__(self, algorithm='kmeans', **kwargs):
        """
        Args:
            algorithm: 'kmeans', 'hdbscan', or 'dbscan'
            **kwargs: Algorithm-specific parameters
        """
        self.algorithm = algorithm
        self.kwargs = kwargs
        self.model = None

    def fit_predict(self, embeddings):
        """
        Cluster embeddings and return labels.

        Args:
            embeddings: np.array of shape (n_images, embedding_dim)

        Returns:
            np.array of cluster labels (-1 = noise for HDBSCAN/DBSCAN)
        """
        if self.algorithm == 'kmeans':
            n_clusters = self.kwargs.get('n_clusters', 100)
            self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            return self.model.fit_predict(embeddings)

        elif self.algorithm == 'hdbscan':
            min_cluster_size = self.kwargs.get('min_cluster_size', 5)
            self.model = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                metric='euclidean',
                cluster_selection_method='eom'
            )
            return self.model.fit_predict(embeddings)

        elif self.algorithm == 'dbscan':
            eps = self.kwargs.get('eps', 0.2)
            min_samples = self.kwargs.get('min_samples', 3)
            self.model = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine')
            return self.model.fit_predict(embeddings)

    def get_cluster_stats(self, labels):
        """Get statistics about clusters."""
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)
        return {
            'n_clusters': len(unique),
            'n_noise': np.sum(labels == -1),
            'cluster_sizes': dict(zip(unique.tolist(), counts.tolist())),
            'mean_cluster_size': np.mean(counts),
            'median_cluster_size': np.median(counts)
        }
```

### Layer 3: User Mapping

```python
import pandas as pd
from collections import defaultdict

class UserClusterMapper:
    """Map users to the image clusters they appear in."""

    def __init__(self, min_images_per_cluster=1):
        """
        Args:
            min_images_per_cluster: Minimum images a user needs in a cluster
        """
        self.min_images = min_images_per_cluster

    def build_user_cluster_matrix(self, metadata_df, cluster_labels):
        """
        Build matrix of user → cluster → count.

        Args:
            metadata_df: DataFrame with image_id, user_id columns
            cluster_labels: np.array of cluster assignments per image

        Returns:
            DataFrame with user_id, cluster_id, image_count
        """
        # Add cluster labels to metadata
        metadata_df = metadata_df.copy()
        metadata_df['cluster_id'] = cluster_labels

        # Filter out noise points (cluster_id = -1)
        metadata_df = metadata_df[metadata_df['cluster_id'] >= 0]

        # Count images per user per cluster
        user_cluster_counts = metadata_df.groupby(['user_id', 'cluster_id']).size()
        user_cluster_counts = user_cluster_counts.reset_index(name='image_count')

        # Filter by minimum images
        user_cluster_counts = user_cluster_counts[
            user_cluster_counts['image_count'] >= self.min_images
        ]

        return user_cluster_counts

    def get_user_clusters(self, user_cluster_matrix):
        """
        Get set of clusters for each user.

        Returns:
            Dict[user_id, Set[cluster_id]]
        """
        user_clusters = defaultdict(set)
        for _, row in user_cluster_matrix.iterrows():
            user_clusters[row['user_id']].add(row['cluster_id'])
        return dict(user_clusters)
```

### Layer 4: Coordination Detection

```python
from itertools import combinations
import pandas as pd

class CoordinationDetector:
    """Find users who share multiple image clusters."""

    def __init__(self, min_shared_clusters=2):
        """
        Args:
            min_shared_clusters: Minimum clusters two users must share
        """
        self.min_shared = min_shared_clusters

    def find_coordinated_pairs(self, user_clusters):
        """
        Find all user pairs sharing enough clusters.

        Args:
            user_clusters: Dict[user_id, Set[cluster_id]]

        Returns:
            DataFrame with user_a, user_b, shared_clusters, shared_count
        """
        users = list(user_clusters.keys())
        coordinated_pairs = []

        for user_a, user_b in combinations(users, 2):
            clusters_a = user_clusters[user_a]
            clusters_b = user_clusters[user_b]
            shared = clusters_a & clusters_b

            if len(shared) >= self.min_shared:
                coordinated_pairs.append({
                    'user_a': user_a,
                    'user_b': user_b,
                    'shared_clusters': list(shared),
                    'shared_count': len(shared),
                    'clusters_a_count': len(clusters_a),
                    'clusters_b_count': len(clusters_b)
                })

        return pd.DataFrame(coordinated_pairs)

    def group_coordinated_users(self, coordinated_pairs_df):
        """
        Group coordinated pairs into communities.

        Uses connected components: if A-B and B-C are coordinated,
        then {A, B, C} form a group.
        """
        import networkx as nx

        G = nx.Graph()
        for _, row in coordinated_pairs_df.iterrows():
            G.add_edge(row['user_a'], row['user_b'], weight=row['shared_count'])

        # Find connected components
        groups = list(nx.connected_components(G))

        return [list(group) for group in groups]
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

### Step 2: Cluster Images

```bash
python -m image_clustering.cli \
  --embeddings ../CO-IMAGE/output/embeddings/ \
  --output output/image_clusters/ \
  --algorithm hdbscan \
  --min-cluster-size 5
```

### Step 3: Map Users to Clusters

```bash
python -m user_mapping.cli \
  --clusters output/image_clusters/clusters.parquet \
  --metadata ../CO-IMAGE/output/embeddings/metadata.parquet \
  --output output/user_mapping/ \
  --min-images 1
```

### Step 4: Detect Coordination

```bash
python -m coordination.cli \
  --user-mapping output/user_mapping/user_cluster_matrix.parquet \
  --output output/coordinated_users/ \
  --min-shared-clusters 2
```

---

## Comparison with Co-Image

| Aspect | Co-Image | Image-Centric |
|--------|----------|---------------|
| **Primary entity** | Users | Images |
| **Similarity** | Pairwise image similarity | Cluster membership |
| **User relationship** | Direct (graph edges) | Derived (shared clusters) |
| **Transitivity** | Via graph (A-B, B-C → community) | Via cluster overlap |
| **Output** | User communities | User pairs + optional grouping |
| **Interpretability** | "Users share similar images" | "Users appear in same visual themes" |

---

## Expected Results

### Hypothesis

Image-Centric Clustering will:
- **Find different patterns:** Groups users by visual theme, not pairwise similarity
- **Struggle with user assignment:** Users may span many clusters
- **Miss fine-grained coordination:** Cluster boundaries may split coordinated pairs
- **Better for thematic analysis:** "These users all post protest images"

### What This Comparison Proves

If Image-Centric performs similarly to Co-Image:
- Alternative architectures can work; choice depends on use case

If Co-Image outperforms Image-Centric:
- User-centric graph approach better captures coordination structure
- Pairwise similarity more informative than cluster co-membership

---

## Ablation Experiments

### Experiment 1: Clustering Algorithm Comparison
```bash
for ALG in kmeans hdbscan dbscan; do
  python -m image_clustering.cli --algorithm $ALG --output output/clusters_${ALG}/
  # ... continue pipeline
done
```

### Experiment 2: Number of Clusters (K-Means)
```bash
for K in 50 100 200 500; do
  python -m image_clustering.cli --algorithm kmeans --n-clusters $K --output output/clusters_k${K}/
done
```

### Experiment 3: Shared Clusters Threshold
```bash
for THRESH in 2 3 5; do
  python -m coordination.cli --min-shared-clusters $THRESH --output output/coord_t${THRESH}/
done
```

---

## Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
hdbscan>=0.8.0
networkx>=2.6.0
```

---

## Implementation Status

| Component | Status | Priority |
|-----------|--------|----------|
| image_clustering/clusterer.py | Not Started | High |
| image_clustering/cli.py | Not Started | High |
| user_mapping/mapper.py | Not Started | High |
| user_mapping/cli.py | Not Started | High |
| coordination/detector.py | Not Started | High |
| coordination/cli.py | Not Started | High |
| Ablation scripts | Not Started | Medium |

---

## Related Documentation

- [Co-Image Pipeline](../CO-IMAGE/README.md) — Main pipeline (user-centric baseline)
- [Main Project README](../README.md) — Research overview
