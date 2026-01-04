"""
Perceptual Hash (pHash) module.

DCT-based perceptual hashing - best for general-purpose near-duplicate detection.
"""

from .hasher import PerceptualHasher

__all__ = ['PerceptualHasher']
