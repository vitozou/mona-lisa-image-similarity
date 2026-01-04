"""
Pair extraction module for DIRECT_PAIRWISE pipeline.

Layer 3: Extract coordinated user pairs from image similarity pairs.
This is the unique layer that differentiates DIRECT_PAIRWISE from CO-IMAGE.
"""

from .extractor import PairExtractor

__all__ = [
    'PairExtractor',
]
