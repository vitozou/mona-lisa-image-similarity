"""
Cryptographic hasher for EXACT_HASH pipeline.

Computes MD5 or SHA256 hashes for exact image matching.
Only detects byte-identical copies (zero tolerance for modification).
"""

import hashlib
from pathlib import Path
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


# Available hash algorithms
ALGORITHMS = {
    'md5': hashlib.md5,
    'sha256': hashlib.sha256,
}


class CryptoHasher:
    """
    Cryptographic hasher for exact image matching.

    Uses MD5 or SHA256 to compute file content hashes.
    Any modification to a file results in a completely different hash.
    """

    def __init__(self, algorithm: str = 'md5'):
        """
        Initialize the hasher.

        Args:
            algorithm: Hash algorithm to use ('md5' or 'sha256')

        Raises:
            ValueError: If algorithm is not recognized
        """
        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm: {algorithm}. "
                f"Available: {list(ALGORITHMS.keys())}"
            )

        self.algorithm = algorithm
        self._hash_func = ALGORITHMS[algorithm]

        # Hash output sizes
        self._hash_bits = {
            'md5': 128,
            'sha256': 256,
        }

    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return self.algorithm

    @property
    def hash_bits(self) -> int:
        """Return the number of bits in the hash output."""
        return self._hash_bits[self.algorithm]

    @property
    def hash_hex_length(self) -> int:
        """Return the length of the hex string output."""
        return self.hash_bits // 4

    def compute_hash(self, file_path: str) -> str:
        """
        Compute cryptographic hash of file contents.

        Args:
            file_path: Path to the file to hash

        Returns:
            Hex string of the hash

        Raises:
            FileNotFoundError: If file doesn't exist
            IOError: If file can't be read
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        hasher = self._hash_func()

        # Read file in chunks for memory efficiency
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                hasher.update(chunk)

        return hasher.hexdigest()

    def hash_single(self, image_path: str) -> str:
        """
        Hash a single image file.

        Args:
            image_path: Path to the image file

        Returns:
            Hex string of the hash
        """
        return self.compute_hash(image_path)

    def hash_images(
        self,
        image_paths: List[str],
        skip_invalid: bool = True
    ) -> Tuple[List[str], List[int]]:
        """
        Hash multiple images.

        Args:
            image_paths: List of paths to image files
            skip_invalid: If True, skip files that can't be hashed;
                          if False, raise on error

        Returns:
            Tuple of:
                - hashes: List of hex hash strings
                - valid_indices: List of indices of successfully hashed files
        """
        hashes = []
        valid_indices = []

        for idx, path in enumerate(image_paths):
            try:
                hash_hex = self.compute_hash(path)
                hashes.append(hash_hex)
                valid_indices.append(idx)
            except Exception as e:
                if skip_invalid:
                    logger.warning(f"Skipping invalid file {path}: {e}")
                else:
                    raise

        return hashes, valid_indices

    def __repr__(self) -> str:
        return f"CryptoHasher(algorithm='{self.algorithm}', bits={self.hash_bits})"


def get_hasher(algorithm: str = 'md5') -> CryptoHasher:
    """
    Factory function to create a hasher.

    Args:
        algorithm: Hash algorithm ('md5' or 'sha256')

    Returns:
        CryptoHasher instance
    """
    return CryptoHasher(algorithm=algorithm)


__all__ = [
    'CryptoHasher',
    'ALGORITHMS',
    'get_hasher',
]
