"""
Shared utilities for perceptual hashing.

Re-exports common utilities from CO-IMAGE and adds hash-specific functions.
"""

import sys
import importlib.util
from pathlib import Path

# Load CO-IMAGE utils module (hyphen in name requires special handling)
_project_root = Path(__file__).parent.parent.parent
_coimage_utils_path = _project_root / "CO-IMAGE" / "embeddings" / "image" / "utils.py"

spec = importlib.util.spec_from_file_location("coimage_utils", _coimage_utils_path)
_coimage_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_coimage_utils)

# Re-export from CO-IMAGE
hash_image_path = _coimage_utils.hash_image_path
validate_image = _coimage_utils.validate_image
load_image = _coimage_utils.load_image
read_scraper_data = _coimage_utils.read_scraper_data

# Hash-specific utilities

def hash_to_int(hash_obj) -> int:
    """
    Convert imagehash.ImageHash object to integer.

    Args:
        hash_obj: ImageHash object from imagehash library

    Returns:
        Integer representation of the hash
    """
    return int(str(hash_obj), 16)


def int_to_hex(hash_int: int, hash_bits: int = 64) -> str:
    """
    Convert integer hash to hexadecimal string.

    Args:
        hash_int: Integer hash value
        hash_bits: Number of bits in the hash (64 or 256)

    Returns:
        Hexadecimal string representation (zero-padded)
    """
    hex_chars = hash_bits // 4
    return format(hash_int, f'0{hex_chars}x')


def hamming_distance(hash1_int: int, hash2_int: int) -> int:
    """
    Compute Hamming distance between two hash integers.

    Args:
        hash1_int: First hash as integer
        hash2_int: Second hash as integer

    Returns:
        Number of differing bits
    """
    xor = hash1_int ^ hash2_int
    return bin(xor).count('1')


def hamming_to_similarity(distance: int, hash_bits: int = 64) -> float:
    """
    Convert Hamming distance to similarity score.

    Args:
        distance: Hamming distance (number of differing bits)
        hash_bits: Total number of bits in the hash

    Returns:
        Similarity score in [0, 1] where 1 = identical
    """
    return 1.0 - (distance / hash_bits)


__all__ = [
    # Re-exported from CO-IMAGE
    'hash_image_path',
    'validate_image',
    'load_image',
    'read_scraper_data',
    # Hash-specific utilities
    'hash_to_int',
    'int_to_hex',
    'hamming_distance',
    'hamming_to_similarity',
]
