"""
Coordination Detection module for IMAGE-CENTRIC_CLUSTERING pipeline.

Layer 4: Detect coordinated users by finding pairs sharing multiple clusters.
"""

from .detector import CoordinationDetector, load_user_clusters

__all__ = ['CoordinationDetector', 'load_user_clusters']
