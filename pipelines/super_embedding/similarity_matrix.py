"""
Cluster Similarity Matrix computation.

Computes pairwise similarity between cluster centroids (super embeddings)
to find related topics/clusters.
"""

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

logger = logging.getLogger(__name__)


class ClusterSimilarityMatrix:
    """
    Computes pairwise similarity between cluster centroids.

    Supports cosine similarity (recommended for normalized embeddings)
    and euclidean distance-based similarity.
    """

    def __init__(self, metric: str = 'cosine'):
        """
        Initialize similarity matrix calculator.

        Args:
            metric: 'cosine' or 'euclidean'
        """
        if metric not in ['cosine', 'euclidean']:
            raise ValueError(f"Unsupported metric: {metric}. Use 'cosine' or 'euclidean'")

        self.metric = metric
        self.similarity_matrix = None
        self.stats = {}

    def compute_similarity(self, centroids: np.ndarray) -> np.ndarray:
        """
        Compute pairwise similarity between all centroids.

        Args:
            centroids: (K, dim) array of cluster centroids

        Returns:
            similarity_matrix: (K, K) symmetric similarity matrix
        """
        logger.info(f"Computing {self.metric} similarity matrix for {len(centroids)} centroids...")

        if self.metric == 'cosine':
            # Cosine similarity: values in [-1, 1], typically [0, 1] for normalized vectors
            self.similarity_matrix = cosine_similarity(centroids)
        else:
            # Euclidean distance: convert to similarity
            distances = euclidean_distances(centroids)
            # Convert to similarity: 1 / (1 + distance)
            self.similarity_matrix = 1 / (1 + distances)

        # Compute statistics
        # Get upper triangle (excluding diagonal) for stats
        upper_tri = np.triu_indices(len(centroids), k=1)
        similarities = self.similarity_matrix[upper_tri]

        self.stats = {
            'n_clusters': len(centroids),
            'metric': self.metric,
            'n_pairs': len(similarities),
            'similarity_stats': {
                'min': float(similarities.min()) if len(similarities) > 0 else 0,
                'max': float(similarities.max()) if len(similarities) > 0 else 0,
                'mean': float(similarities.mean()) if len(similarities) > 0 else 0,
                'std': float(similarities.std()) if len(similarities) > 0 else 0,
                'median': float(np.median(similarities)) if len(similarities) > 0 else 0
            }
        }

        logger.info(f"Similarity range: [{self.stats['similarity_stats']['min']:.3f}, "
                    f"{self.stats['similarity_stats']['max']:.3f}], "
                    f"mean: {self.stats['similarity_stats']['mean']:.3f}")

        return self.similarity_matrix

    def get_edges_above_threshold(
        self,
        threshold: float,
        cluster_ids: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Get cluster pairs with similarity above threshold.

        Args:
            threshold: Minimum similarity threshold
            cluster_ids: Optional array of cluster IDs (if None, uses indices)

        Returns:
            DataFrame with columns: cluster_a, cluster_b, similarity
        """
        if self.similarity_matrix is None:
            raise ValueError("Must call compute_similarity() first")

        n = len(self.similarity_matrix)

        if cluster_ids is None:
            cluster_ids = np.arange(n)

        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.similarity_matrix[i, j]
                if sim >= threshold:
                    edges.append({
                        'cluster_a': int(cluster_ids[i]),
                        'cluster_b': int(cluster_ids[j]),
                        'similarity': float(sim)
                    })

        edges_df = pd.DataFrame(edges)

        # Sort by similarity descending
        if len(edges_df) > 0:
            edges_df = edges_df.sort_values('similarity', ascending=False).reset_index(drop=True)

        logger.info(f"Found {len(edges_df)} cluster pairs above threshold {threshold}")

        # Add edge counts at various thresholds to stats
        self.stats['edges_above_threshold'] = {
            str(threshold): len(edges_df)
        }

        return edges_df

    def get_threshold_analysis(self) -> Dict[float, int]:
        """
        Analyze number of edges at various thresholds.

        Returns:
            Dict mapping threshold to number of edges above that threshold
        """
        if self.similarity_matrix is None:
            raise ValueError("Must call compute_similarity() first")

        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        analysis = {}

        upper_tri = np.triu_indices(len(self.similarity_matrix), k=1)
        similarities = self.similarity_matrix[upper_tri]

        for t in thresholds:
            analysis[t] = int((similarities >= t).sum())

        return analysis

    def get_stats(self) -> Dict:
        """Get statistics from the last computation."""
        return self.stats

    def get_most_similar_clusters(
        self,
        cluster_idx: int,
        top_k: int = 5,
        cluster_ids: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Get the most similar clusters to a given cluster.

        Args:
            cluster_idx: Index of the query cluster
            top_k: Number of similar clusters to return
            cluster_ids: Optional array of cluster IDs

        Returns:
            DataFrame with cluster_id and similarity
        """
        if self.similarity_matrix is None:
            raise ValueError("Must call compute_similarity() first")

        n = len(self.similarity_matrix)
        if cluster_ids is None:
            cluster_ids = np.arange(n)

        # Get similarities to all other clusters
        sims = self.similarity_matrix[cluster_idx].copy()
        sims[cluster_idx] = -1  # Exclude self

        # Get top-k indices
        top_indices = np.argsort(sims)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                'cluster_id': int(cluster_ids[idx]),
                'similarity': float(sims[idx])
            })

        return pd.DataFrame(results)
