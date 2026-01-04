"""
User Cluster Mapper for IMAGE-CENTRIC_CLUSTERING pipeline.

Maps users to their image clusters by joining cluster assignments
with user metadata and aggregating by (user_id, cluster_id).
"""

import pandas as pd
import numpy as np
from typing import Dict, Set, Optional
import logging

logger = logging.getLogger(__name__)


class UserClusterMapper:
    """
    Map users to their image clusters.

    Joins image cluster assignments with user metadata to create
    a user-cluster co-occurrence matrix.
    """

    def __init__(self, min_images_per_cluster: int = 1):
        """
        Initialize UserClusterMapper.

        Args:
            min_images_per_cluster: Minimum images a user must have in a cluster
                                   to count that user-cluster relationship.
                                   Default: 1 (include all relationships)
        """
        self.min_images_per_cluster = min_images_per_cluster
        self.stats_ = None

    def build_user_cluster_matrix(
        self,
        clusters_df: pd.DataFrame,
        metadata_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Join clusters with metadata and aggregate by user+cluster.

        Args:
            clusters_df: DataFrame with columns (image_id, cluster_id)
            metadata_df: DataFrame with columns (media_id, user_id, ...)

        Returns:
            DataFrame with columns (user_id, cluster_id, image_count)
        """
        logger.info(f"Building user-cluster matrix from {len(clusters_df)} images")

        # Validate input columns
        if 'image_id' not in clusters_df.columns:
            raise ValueError("clusters_df must have 'image_id' column")
        if 'cluster_id' not in clusters_df.columns:
            raise ValueError("clusters_df must have 'cluster_id' column")
        if 'media_id' not in metadata_df.columns:
            raise ValueError("metadata_df must have 'media_id' column")
        if 'user_id' not in metadata_df.columns:
            raise ValueError("metadata_df must have 'user_id' column")

        # Filter out noise points (cluster_id = -1)
        valid_clusters = clusters_df[clusters_df['cluster_id'] >= 0].copy()
        n_noise = len(clusters_df) - len(valid_clusters)
        if n_noise > 0:
            logger.info(f"Filtered {n_noise} noise points (cluster_id=-1)")

        if len(valid_clusters) == 0:
            logger.warning("No valid clusters after filtering noise")
            return pd.DataFrame(columns=['user_id', 'cluster_id', 'image_count'])

        # Join clusters with metadata on image_id = media_id
        merged = valid_clusters.merge(
            metadata_df[['media_id', 'user_id']],
            left_on='image_id',
            right_on='media_id',
            how='inner'
        )

        n_matched = len(merged)
        n_unmatched = len(valid_clusters) - n_matched
        if n_unmatched > 0:
            logger.warning(f"{n_unmatched} images could not be matched to metadata")

        logger.info(f"Matched {n_matched} images to user metadata")

        # Group by (user_id, cluster_id) and count images
        user_cluster_counts = merged.groupby(
            ['user_id', 'cluster_id']
        ).size().reset_index(name='image_count')

        logger.info(f"Found {len(user_cluster_counts)} unique user-cluster pairs")

        # Apply minimum images filter
        if self.min_images_per_cluster > 1:
            before_filter = len(user_cluster_counts)
            user_cluster_counts = user_cluster_counts[
                user_cluster_counts['image_count'] >= self.min_images_per_cluster
            ]
            after_filter = len(user_cluster_counts)
            logger.info(
                f"Applied min_images filter ({self.min_images_per_cluster}): "
                f"{before_filter} → {after_filter} pairs"
            )

        # Ensure correct column types
        user_cluster_counts['user_id'] = user_cluster_counts['user_id'].astype(str)
        user_cluster_counts['cluster_id'] = user_cluster_counts['cluster_id'].astype(int)
        user_cluster_counts['image_count'] = user_cluster_counts['image_count'].astype(int)

        # Compute statistics
        self._compute_stats(user_cluster_counts, merged)

        return user_cluster_counts.reset_index(drop=True)

    def _compute_stats(self, matrix_df: pd.DataFrame, merged_df: pd.DataFrame) -> None:
        """Compute mapping statistics."""
        if len(matrix_df) == 0:
            self.stats_ = {
                'total_users': 0,
                'total_clusters': 0,
                'total_pairs': 0,
                'total_images': 0,
                'avg_clusters_per_user': 0.0,
                'avg_users_per_cluster': 0.0,
                'avg_images_per_pair': 0.0,
            }
            return

        unique_users = matrix_df['user_id'].nunique()
        unique_clusters = matrix_df['cluster_id'].nunique()
        total_pairs = len(matrix_df)
        total_images = matrix_df['image_count'].sum()

        # Clusters per user
        clusters_per_user = matrix_df.groupby('user_id')['cluster_id'].nunique()

        # Users per cluster
        users_per_cluster = matrix_df.groupby('cluster_id')['user_id'].nunique()

        self.stats_ = {
            'total_users': unique_users,
            'total_clusters': unique_clusters,
            'total_pairs': total_pairs,
            'total_images': int(total_images),
            'avg_clusters_per_user': float(clusters_per_user.mean()),
            'max_clusters_per_user': int(clusters_per_user.max()),
            'avg_users_per_cluster': float(users_per_cluster.mean()),
            'max_users_per_cluster': int(users_per_cluster.max()),
            'avg_images_per_pair': float(matrix_df['image_count'].mean()),
            'min_images_per_cluster': self.min_images_per_cluster,
        }

    def get_user_clusters(self, matrix_df: pd.DataFrame) -> Dict[str, Set[int]]:
        """
        Convert matrix to dictionary mapping users to their clusters.

        Args:
            matrix_df: DataFrame with (user_id, cluster_id, image_count)

        Returns:
            Dictionary: {user_id: {cluster_id, cluster_id, ...}}
        """
        user_clusters = {}

        for user_id in matrix_df['user_id'].unique():
            user_rows = matrix_df[matrix_df['user_id'] == user_id]
            user_clusters[user_id] = set(user_rows['cluster_id'].tolist())

        return user_clusters

    def get_stats(self) -> Dict:
        """
        Get mapping statistics.

        Returns:
            Dictionary with statistics about the user-cluster mapping.
        """
        if self.stats_ is None:
            raise RuntimeError("Must call build_user_cluster_matrix() first")
        return self.stats_

    def __repr__(self) -> str:
        return f"UserClusterMapper(min_images_per_cluster={self.min_images_per_cluster})"


def load_metadata(metadata_path) -> pd.DataFrame:
    """
    Load metadata from a file or directory of shard files.

    Args:
        metadata_path: Path to metadata file or directory

    Returns:
        Combined metadata DataFrame
    """
    from pathlib import Path

    metadata_path = Path(metadata_path)

    if metadata_path.is_file():
        # Single file
        return pd.read_parquet(metadata_path)

    elif metadata_path.is_dir():
        # Directory of shard files
        metadata_files = sorted(metadata_path.glob('metadata_*.parquet'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata files found in {metadata_path}")

        dfs = []
        for f in metadata_files:
            dfs.append(pd.read_parquet(f))

        return pd.concat(dfs, ignore_index=True)

    else:
        raise FileNotFoundError(f"Metadata path not found: {metadata_path}")
