"""
Super Embedding module for computing cluster centroids.

Works with any pipeline that produces clusters:
- IMAGE-CENTRIC_CLUSTERING (image clusters from HDBSCAN)
- CO-IMAGE (user clusters from Louvain)

Super embeddings are computed by averaging all embeddings within each cluster,
creating a single representative vector for each cluster/topic.
"""

from .centroid_calculator import CentroidCalculator
from .similarity_matrix import ClusterSimilarityMatrix

__all__ = ['CentroidCalculator', 'ClusterSimilarityMatrix']
