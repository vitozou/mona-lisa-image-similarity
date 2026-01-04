"""
Utility functions for image clustering.

Provides functions for:
- Loading sharded embeddings from Layer 1
- Computing clustering statistics
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
import logging

logger = logging.getLogger(__name__)


def load_embeddings(embeddings_dir: Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Load all embedding shards and metadata into memory.

    Args:
        embeddings_dir: Directory containing embeddings_XXXX.npy and metadata_XXXX.parquet

    Returns:
        Tuple of (embeddings array, metadata DataFrame)
        - embeddings: shape (N, embedding_dim) float32
        - metadata: DataFrame with media_id, user_id, etc.

    Raises:
        FileNotFoundError: If no embedding files found
        ValueError: If embeddings and metadata counts don't match
    """
    embeddings_dir = Path(embeddings_dir)

    # Find embedding shard files
    embedding_files = sorted(embeddings_dir.glob('embeddings_*.npy'))
    metadata_files = sorted(embeddings_dir.glob('metadata_*.parquet'))

    if not embedding_files:
        raise FileNotFoundError(f"No embedding files found in {embeddings_dir}")

    if not metadata_files:
        raise FileNotFoundError(f"No metadata files found in {embeddings_dir}")

    logger.info(f"Loading {len(embedding_files)} embedding shards from {embeddings_dir}")

    # Load all embeddings
    all_embeddings = []
    for emb_file in embedding_files:
        try:
            embeddings = np.load(emb_file)
            all_embeddings.append(embeddings)
            logger.debug(f"Loaded {emb_file.name}: {embeddings.shape}")
        except Exception as e:
            logger.warning(f"Could not load {emb_file}: {e}")

    if not all_embeddings:
        raise ValueError("No valid embedding files could be loaded")

    # Concatenate all embeddings
    embeddings = np.vstack(all_embeddings)
    logger.info(f"Total embeddings: {embeddings.shape}")

    # Load all metadata
    all_metadata = []
    for meta_file in metadata_files:
        try:
            df = pd.read_parquet(meta_file)
            all_metadata.append(df)
        except Exception as e:
            logger.warning(f"Could not load {meta_file}: {e}")

    if not all_metadata:
        raise ValueError("No valid metadata files could be loaded")

    metadata = pd.concat(all_metadata, ignore_index=True)
    logger.info(f"Total metadata records: {len(metadata)}")

    # Validate counts match
    if len(embeddings) != len(metadata):
        raise ValueError(
            f"Embedding count ({len(embeddings)}) != metadata count ({len(metadata)})"
        )

    return embeddings, metadata


def get_cluster_stats(labels: np.ndarray) -> Dict:
    """
    Compute statistics about clustering results.

    Args:
        labels: Array of cluster assignments (may include -1 for noise)

    Returns:
        Dictionary with:
        - n_clusters: Number of unique clusters (excluding noise)
        - n_noise: Number of noise points (label=-1)
        - noise_ratio: Fraction of points that are noise
        - cluster_sizes: Dict mapping cluster_id to size
        - min_cluster_size: Size of smallest cluster
        - max_cluster_size: Size of largest cluster
        - mean_cluster_size: Average cluster size
        - median_cluster_size: Median cluster size
    """
    unique_labels = np.unique(labels)

    # Count noise points
    n_noise = int(np.sum(labels == -1))
    noise_ratio = n_noise / len(labels) if len(labels) > 0 else 0.0

    # Get cluster labels (excluding noise)
    cluster_labels = unique_labels[unique_labels >= 0]
    n_clusters = len(cluster_labels)

    # Compute cluster sizes
    cluster_sizes = {}
    for label in cluster_labels:
        cluster_sizes[int(label)] = int(np.sum(labels == label))

    sizes = list(cluster_sizes.values()) if cluster_sizes else [0]

    return {
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'noise_ratio': noise_ratio,
        'cluster_sizes': cluster_sizes,
        'min_cluster_size': min(sizes) if sizes else 0,
        'max_cluster_size': max(sizes) if sizes else 0,
        'mean_cluster_size': float(np.mean(sizes)) if sizes else 0.0,
        'median_cluster_size': float(np.median(sizes)) if sizes else 0.0,
        'total_clustered': len(labels) - n_noise,
    }


def print_cluster_stats(stats: Dict) -> None:
    """Print clustering statistics in a formatted way."""
    logger.info("=" * 50)
    logger.info("Clustering Statistics:")
    logger.info(f"  Total clusters: {stats['n_clusters']}")
    logger.info(f"  Total clustered images: {stats['total_clustered']}")
    logger.info(f"  Noise points: {stats['n_noise']} ({stats['noise_ratio']*100:.1f}%)")
    logger.info(f"  Cluster size range: {stats['min_cluster_size']} - {stats['max_cluster_size']}")
    logger.info(f"  Mean cluster size: {stats['mean_cluster_size']:.1f}")
    logger.info(f"  Median cluster size: {stats['median_cluster_size']:.1f}")
    logger.info("=" * 50)


def get_cluster_distribution(labels: np.ndarray, top_n: int = 10) -> List[Tuple[int, int]]:
    """
    Get the distribution of cluster sizes.

    Args:
        labels: Array of cluster assignments
        top_n: Number of largest clusters to return

    Returns:
        List of (cluster_id, size) tuples, sorted by size descending
    """
    unique, counts = np.unique(labels[labels >= 0], return_counts=True)
    sorted_indices = np.argsort(-counts)  # Sort descending

    distribution = [
        (int(unique[i]), int(counts[i]))
        for i in sorted_indices[:top_n]
    ]

    return distribution
