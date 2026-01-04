"""
Hashing algorithms for perceptual image hashing.

Available hashers:
- PerceptualHasher (pHash): DCT-based, best general-purpose
- DifferenceHasher (dHash): Gradient-based, robust to brightness changes
- AverageHasher (aHash): Simplest, fastest, least robust
"""

from .base_hasher import BaseHasher
from .phash.hasher import PerceptualHasher
from .dhash.hasher import DifferenceHasher
from .ahash.hasher import AverageHasher

# Algorithm name to class mapping
HASHERS = {
    'phash': PerceptualHasher,
    'dhash': DifferenceHasher,
    'ahash': AverageHasher,
}


def get_hasher(algorithm: str, hash_size: int = 8) -> BaseHasher:
    """
    Factory function to get a hasher by algorithm name.

    Args:
        algorithm: One of 'phash', 'dhash', 'ahash'
        hash_size: Hash size parameter (8 for 64-bit, 16 for 256-bit)

    Returns:
        Hasher instance

    Raises:
        ValueError: If algorithm is not recognized
    """
    if algorithm not in HASHERS:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. "
            f"Available: {list(HASHERS.keys())}"
        )
    return HASHERS[algorithm](hash_size=hash_size)


__all__ = [
    'BaseHasher',
    'PerceptualHasher',
    'DifferenceHasher',
    'AverageHasher',
    'HASHERS',
    'get_hasher',
]
