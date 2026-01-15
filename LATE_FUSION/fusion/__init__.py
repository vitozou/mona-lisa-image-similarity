"""
Late Fusion Module

Score-level combination of image and text similarity scores.
Supports multiple fusion methods: weighted average, max, geometric mean, harmonic mean.
"""

from .score_combiner import LateFusionCombiner

__all__ = ["LateFusionCombiner"]
