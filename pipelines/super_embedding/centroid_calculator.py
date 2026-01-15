"""
Centroid Calculator for computing super embeddings from clusters.

Super embeddings (centroids) are computed by averaging all embeddings
within each cluster, creating a single representative vector per cluster.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CentroidCalculator:
    """
    Computes cluster centroids (super embeddings) from image embeddings.

    Supports two modes:
    - Image clusters: Direct mapping from cluster_id to embedding indices
    - User clusters: Aggregate embeddings from all images by users in each cluster
    """

    def __init__(self, normalize: bool = True):
        """
        Initialize the centroid calculator.

        Args:
            normalize: If True, L2-normalize centroids to unit length.
                       Recommended for cosine similarity comparisons.
        """
        self.normalize = normalize
        self.stats = {}

    def compute_centroids_from_image_clusters(
        self,
        embeddings: np.ndarray,
        cluster_assignments: pd.DataFrame,
        metadata: pd.DataFrame
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Compute centroids for image-level clusters (e.g., HDBSCAN output).

        Args:
            embeddings: (N, dim) array of image embeddings
            cluster_assignments: DataFrame with 'image_id' and 'cluster_id' columns
            metadata: DataFrame with 'media_id' and 'embedding_idx' columns

        Returns:
            centroids: (K, dim) array of cluster centroids
            centroid_metadata: DataFrame with cluster info and representative images
        """
        logger.info("Computing centroids from image clusters...")

        # Create mapping from image_id to embedding index
        id_to_idx = dict(zip(metadata['media_id'], metadata['embedding_idx']))

        # Get valid clusters (exclude noise: cluster_id == -1)
        valid_clusters = cluster_assignments[cluster_assignments['cluster_id'] >= 0]
        unique_clusters = sorted(valid_clusters['cluster_id'].unique())

        logger.info(f"Found {len(unique_clusters)} valid clusters (excluding noise)")

        centroids = []
        centroid_meta = []

        for cluster_id in unique_clusters:
            # Get images in this cluster
            cluster_images = valid_clusters[valid_clusters['cluster_id'] == cluster_id]['image_id'].tolist()

            # Map to embedding indices
            indices = [id_to_idx[img_id] for img_id in cluster_images if img_id in id_to_idx]

            if len(indices) == 0:
                logger.warning(f"Cluster {cluster_id} has no valid embedding indices, skipping")
                continue

            # Get embeddings for this cluster
            cluster_embeddings = embeddings[indices]

            # Compute centroid (mean)
            centroid = cluster_embeddings.mean(axis=0)

            # Optionally normalize
            if self.normalize:
                norm = np.linalg.norm(centroid)
                if norm > 0:
                    centroid = centroid / norm

            # Find representative images (closest to centroid)
            representative_ids = self._select_representative_images(
                cluster_embeddings, centroid, cluster_images, n=5
            )

            # Get sample users from this cluster
            cluster_meta = metadata[metadata['media_id'].isin(cluster_images)]
            sample_users = cluster_meta['user_id'].unique()[:5].tolist()
            user_count = cluster_meta['user_id'].nunique()

            centroids.append(centroid)
            centroid_meta.append({
                'cluster_id': cluster_id,
                'centroid_idx': len(centroids) - 1,
                'cluster_size': len(cluster_images),
                'representative_image_ids': representative_ids,
                'sample_users': sample_users,
                'user_count': user_count
            })

        centroids = np.array(centroids, dtype=np.float32)
        centroid_metadata = pd.DataFrame(centroid_meta)

        # Store stats
        self.stats = {
            'n_clusters': len(centroids),
            'embedding_dim': embeddings.shape[1],
            'normalized': self.normalize,
            'cluster_sizes': {
                'min': int(centroid_metadata['cluster_size'].min()),
                'max': int(centroid_metadata['cluster_size'].max()),
                'mean': float(centroid_metadata['cluster_size'].mean()),
                'median': float(centroid_metadata['cluster_size'].median())
            },
            'total_clustered_images': int(centroid_metadata['cluster_size'].sum())
        }

        logger.info(f"Computed {len(centroids)} centroids with shape {centroids.shape}")
        return centroids, centroid_metadata

    def compute_centroids_from_user_clusters(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        user_clusters: pd.DataFrame
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Compute centroids for user-level clusters (e.g., Louvain community output).

        For each user cluster, aggregates embeddings from all images posted by
        users in that cluster.

        Args:
            embeddings: (N, dim) array of image embeddings
            metadata: DataFrame with 'media_id', 'user_id', 'embedding_idx' columns
            user_clusters: DataFrame with 'user_id' and 'cluster_id' columns

        Returns:
            centroids: (K, dim) array of cluster centroids
            centroid_metadata: DataFrame with cluster info
        """
        logger.info("Computing centroids from user clusters...")

        # Get valid clusters (exclude noise if any)
        if 'cluster_id' in user_clusters.columns:
            valid_clusters = user_clusters[user_clusters['cluster_id'] >= 0]
        else:
            valid_clusters = user_clusters

        unique_clusters = sorted(valid_clusters['cluster_id'].unique())
        logger.info(f"Found {len(unique_clusters)} user clusters")

        # Create user_id to cluster_id mapping
        user_to_cluster = dict(zip(valid_clusters['user_id'], valid_clusters['cluster_id']))

        centroids = []
        centroid_meta = []

        for cluster_id in unique_clusters:
            # Get users in this cluster
            cluster_users = valid_clusters[valid_clusters['cluster_id'] == cluster_id]['user_id'].tolist()

            # Get all images from these users
            cluster_images_meta = metadata[metadata['user_id'].isin(cluster_users)]

            if len(cluster_images_meta) == 0:
                logger.warning(f"User cluster {cluster_id} has no images, skipping")
                continue

            # Get embedding indices
            indices = cluster_images_meta['embedding_idx'].values

            # Get embeddings for all images in this user cluster
            cluster_embeddings = embeddings[indices]

            # Compute centroid (mean of all images from users in cluster)
            centroid = cluster_embeddings.mean(axis=0)

            # Optionally normalize
            if self.normalize:
                norm = np.linalg.norm(centroid)
                if norm > 0:
                    centroid = centroid / norm

            # Find representative images
            image_ids = cluster_images_meta['media_id'].tolist()
            representative_ids = self._select_representative_images(
                cluster_embeddings, centroid, image_ids, n=5
            )

            centroids.append(centroid)
            centroid_meta.append({
                'cluster_id': cluster_id,
                'centroid_idx': len(centroids) - 1,
                'cluster_size': len(cluster_users),  # Number of users
                'image_count': len(cluster_images_meta),  # Number of images
                'representative_image_ids': representative_ids,
                'sample_users': cluster_users[:5],
                'user_count': len(cluster_users)
            })

        centroids = np.array(centroids, dtype=np.float32)
        centroid_metadata = pd.DataFrame(centroid_meta)

        # Store stats
        self.stats = {
            'n_clusters': len(centroids),
            'embedding_dim': embeddings.shape[1],
            'normalized': self.normalize,
            'cluster_type': 'user',
            'cluster_sizes': {
                'min': int(centroid_metadata['cluster_size'].min()) if len(centroid_metadata) > 0 else 0,
                'max': int(centroid_metadata['cluster_size'].max()) if len(centroid_metadata) > 0 else 0,
                'mean': float(centroid_metadata['cluster_size'].mean()) if len(centroid_metadata) > 0 else 0,
                'median': float(centroid_metadata['cluster_size'].median()) if len(centroid_metadata) > 0 else 0
            },
            'total_images': int(centroid_metadata['image_count'].sum()) if 'image_count' in centroid_metadata.columns else 0
        }

        logger.info(f"Computed {len(centroids)} centroids with shape {centroids.shape}")
        return centroids, centroid_metadata

    def _select_representative_images(
        self,
        cluster_embeddings: np.ndarray,
        centroid: np.ndarray,
        image_ids: List[str],
        n: int = 5
    ) -> List[str]:
        """
        Select images closest to the centroid as representatives.

        Args:
            cluster_embeddings: (M, dim) embeddings of images in cluster
            centroid: (dim,) centroid vector
            image_ids: List of image IDs corresponding to embeddings
            n: Number of representative images to select

        Returns:
            List of image IDs closest to centroid
        """
        # Compute cosine similarity to centroid
        # Normalize embeddings for cosine similarity
        norms = np.linalg.norm(cluster_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        normalized_emb = cluster_embeddings / norms

        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm > 0:
            normalized_centroid = centroid / centroid_norm
        else:
            normalized_centroid = centroid

        similarities = normalized_emb @ normalized_centroid

        # Get top-n indices
        top_indices = np.argsort(similarities)[-n:][::-1]

        return [image_ids[i] for i in top_indices if i < len(image_ids)]

    def get_stats(self) -> Dict:
        """Get statistics from the last centroid computation."""
        return self.stats
