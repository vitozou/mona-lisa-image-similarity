"""
Image Clusterer for IMAGE-CENTRIC_CLUSTERING pipeline.

Supports multiple clustering algorithms:
- K-Means: Fixed number of clusters, fast
- HDBSCAN: Automatic cluster detection, density-based
- DBSCAN: Density-based, sensitive to eps parameter
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Optional
import logging

from sklearn.cluster import KMeans, DBSCAN

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False

from .utils import get_cluster_stats

logger = logging.getLogger(__name__)


class BaseClusterer(ABC):
    """Abstract base class for clustering algorithms."""

    @abstractmethod
    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Cluster embeddings and return labels.

        Args:
            embeddings: Array of shape (N, dim)

        Returns:
            Array of cluster labels (N,)
        """
        pass

    @abstractmethod
    def get_params(self) -> Dict:
        """Return algorithm parameters."""
        pass


class KMeansClusterer(BaseClusterer):
    """K-Means clustering algorithm."""

    def __init__(
        self,
        n_clusters: int = 100,
        random_state: int = 42,
        n_init: int = 10,
        max_iter: int = 300,
        **kwargs
    ):
        """
        Initialize K-Means clusterer.

        Args:
            n_clusters: Number of clusters to form
            random_state: Random seed for reproducibility
            n_init: Number of initializations
            max_iter: Maximum iterations per run
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter

        self.model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter
        )

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster embeddings using K-Means."""
        logger.info(f"Running K-Means with n_clusters={self.n_clusters}")
        labels = self.model.fit_predict(embeddings)
        return labels

    def get_params(self) -> Dict:
        return {
            'algorithm': 'kmeans',
            'n_clusters': self.n_clusters,
            'random_state': self.random_state,
            'n_init': self.n_init,
            'max_iter': self.max_iter,
        }


class HDBSCANClusterer(BaseClusterer):
    """HDBSCAN clustering algorithm."""

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: Optional[int] = None,
        metric: str = 'euclidean',
        cluster_selection_method: str = 'eom',
        **kwargs
    ):
        """
        Initialize HDBSCAN clusterer.

        Args:
            min_cluster_size: Minimum number of samples in a cluster
            min_samples: Minimum samples for core points (default: min_cluster_size)
            metric: Distance metric ('euclidean', 'cosine', etc.)
            cluster_selection_method: 'eom' (default) or 'leaf'
        """
        if not HDBSCAN_AVAILABLE:
            raise ImportError(
                "hdbscan package not installed. "
                "Install with: pip install hdbscan"
            )

        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples if min_samples else min_cluster_size
        self.metric = metric
        self.cluster_selection_method = cluster_selection_method

        self.model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=self.min_samples,
            metric=metric,
            cluster_selection_method=cluster_selection_method
        )

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster embeddings using HDBSCAN."""
        logger.info(
            f"Running HDBSCAN with min_cluster_size={self.min_cluster_size}, "
            f"metric={self.metric}"
        )
        labels = self.model.fit_predict(embeddings)
        return labels

    def get_params(self) -> Dict:
        return {
            'algorithm': 'hdbscan',
            'min_cluster_size': self.min_cluster_size,
            'min_samples': self.min_samples,
            'metric': self.metric,
            'cluster_selection_method': self.cluster_selection_method,
        }


class DBSCANClusterer(BaseClusterer):
    """DBSCAN clustering algorithm."""

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 3,
        metric: str = 'cosine',
        **kwargs
    ):
        """
        Initialize DBSCAN clusterer.

        Args:
            eps: Maximum distance for neighborhood
            min_samples: Minimum samples for core points
            metric: Distance metric ('euclidean', 'cosine', etc.)
        """
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric

        self.model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric
        )

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster embeddings using DBSCAN."""
        logger.info(
            f"Running DBSCAN with eps={self.eps}, "
            f"min_samples={self.min_samples}, metric={self.metric}"
        )
        labels = self.model.fit_predict(embeddings)
        return labels

    def get_params(self) -> Dict:
        return {
            'algorithm': 'dbscan',
            'eps': self.eps,
            'min_samples': self.min_samples,
            'metric': self.metric,
        }


# Algorithm registry
CLUSTERERS = {
    'kmeans': KMeansClusterer,
    'hdbscan': HDBSCANClusterer,
    'dbscan': DBSCANClusterer,
}


class ImageClusterer:
    """
    Main interface for clustering images.

    Supports K-Means, HDBSCAN, and DBSCAN algorithms.
    """

    def __init__(self, algorithm: str = 'kmeans', **kwargs):
        """
        Initialize ImageClusterer.

        Args:
            algorithm: 'kmeans', 'hdbscan', or 'dbscan'
            **kwargs: Algorithm-specific parameters:
                - kmeans: n_clusters (default: 100)
                - hdbscan: min_cluster_size (default: 5)
                - dbscan: eps (default: 0.5), min_samples (default: 3)
        """
        if algorithm not in CLUSTERERS:
            raise ValueError(
                f"Unknown algorithm: {algorithm}. "
                f"Available: {list(CLUSTERERS.keys())}"
            )

        self.algorithm = algorithm
        self.kwargs = kwargs
        self.clusterer = CLUSTERERS[algorithm](**kwargs)
        self.labels_ = None
        self.stats_ = None

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Cluster embeddings and return labels.

        Args:
            embeddings: Array of shape (N, dim) - image embeddings

        Returns:
            Array of cluster labels (N,)
            - For K-Means: labels are 0 to n_clusters-1
            - For HDBSCAN/DBSCAN: -1 indicates noise points
        """
        # Validate input
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D array, got {embeddings.ndim}D")

        logger.info(f"Clustering {len(embeddings)} embeddings with {self.algorithm}")

        # Run clustering
        self.labels_ = self.clusterer.fit_predict(embeddings)

        # Compute statistics
        self.stats_ = get_cluster_stats(self.labels_)

        return self.labels_

    def get_stats(self) -> Dict:
        """
        Get clustering statistics.

        Returns:
            Dictionary with n_clusters, n_noise, cluster_sizes, etc.
        """
        if self.stats_ is None:
            raise RuntimeError("Must call fit_predict() first")
        return self.stats_

    def get_params(self) -> Dict:
        """Get algorithm parameters."""
        return self.clusterer.get_params()

    def __repr__(self) -> str:
        params = self.clusterer.get_params()
        param_str = ", ".join(f"{k}={v}" for k, v in params.items() if k != 'algorithm')
        return f"ImageClusterer(algorithm='{self.algorithm}', {param_str})"
