"""
Matching module for EXACT_HASH pipeline.

Layer 2: Find byte-identical images by grouping on cryptographic hash.
"""

from .matcher import ExactMatcher

__all__ = [
    'ExactMatcher',
]
