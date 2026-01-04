"""
Hamming Distance Matching module for PERCEPTUAL_HASH pipeline.

Layer 2: Find similar images by comparing perceptual hashes using Hamming distance.
"""

from .matcher import HammingMatcher

__all__ = ['HammingMatcher']
