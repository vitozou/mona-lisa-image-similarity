"""
Intersection Module - M4's unique component

Combines clustering results from image and text pipelines using:
- ClusterMatcher: Match clusters by user overlap
- IntersectionRules: Apply AND/OR/Weighted logic
"""

from DUAL_CLUSTERING.intersection.cluster_matcher import ClusterMatcher
from DUAL_CLUSTERING.intersection.intersection_rules import IntersectionRules

__all__ = ['ClusterMatcher', 'IntersectionRules']
