"""
User Mapping module for IMAGE-CENTRIC_CLUSTERING pipeline.

Layer 3: Map users to their image clusters.
"""

from .mapper import UserClusterMapper, load_metadata

__all__ = ['UserClusterMapper', 'load_metadata']
