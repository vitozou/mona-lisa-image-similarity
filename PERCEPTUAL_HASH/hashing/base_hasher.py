"""
Abstract base class for perceptual hashers.

All hash algorithm implementations (pHash, dHash, aHash) inherit from this class.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
from pathlib import Path
import numpy as np
from PIL import Image
import imagehash
import logging

from .utils import load_image, hash_to_int, int_to_hex

logger = logging.getLogger(__name__)


class BaseHasher(ABC):
    """
    Abstract base class for perceptual image hashers.

    Subclasses must implement:
        - _compute_hash(image): Compute hash for a PIL Image
        - algorithm_name: Property returning the algorithm name
    """

    def __init__(self, hash_size: int = 8):
        """
        Initialize the hasher.

        Args:
            hash_size: Size parameter for hash computation.
                      8 produces 64-bit hash (8x8 = 64 bits)
                      16 produces 256-bit hash (16x16 = 256 bits)
        """
        self.hash_size = hash_size
        self.hash_bits = hash_size * hash_size

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        """Return the algorithm name (e.g., 'phash', 'dhash', 'ahash')."""
        pass

    @abstractmethod
    def _compute_hash(self, image: Image.Image) -> imagehash.ImageHash:
        """
        Compute hash for a single PIL Image.

        Args:
            image: PIL Image object (RGB mode)

        Returns:
            ImageHash object from imagehash library
        """
        pass

    def hash_single(self, image_path: str) -> Tuple[int, str]:
        """
        Hash a single image.

        Args:
            image_path: Path to the image file

        Returns:
            Tuple of (hash_int, hash_hex)

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image can't be processed
        """
        image = load_image(image_path)
        hash_obj = self._compute_hash(image)
        hash_int = hash_to_int(hash_obj)
        hash_hex = int_to_hex(hash_int, self.hash_bits)
        return hash_int, hash_hex

    def hash_images(
        self,
        image_paths: List[str],
        skip_invalid: bool = True
    ) -> Tuple[np.ndarray, List[str], List[int]]:
        """
        Hash multiple images.

        Args:
            image_paths: List of paths to image files
            skip_invalid: If True, skip invalid images; if False, raise on error

        Returns:
            Tuple of:
                - hash_ints: numpy array of int64 hash values
                - hash_hexes: list of hex string representations
                - valid_indices: list of indices of successfully hashed images
        """
        hash_ints = []
        hash_hexes = []
        valid_indices = []

        for idx, path in enumerate(image_paths):
            try:
                hash_int, hash_hex = self.hash_single(path)
                hash_ints.append(hash_int)
                hash_hexes.append(hash_hex)
                valid_indices.append(idx)
            except Exception as e:
                if skip_invalid:
                    logger.warning(f"Skipping invalid image {path}: {e}")
                else:
                    raise

        # Use object dtype to handle large hash values (>64 bits can exceed int64 max)
        # The actual dtype will be set correctly when saving to parquet
        return np.array(hash_ints, dtype=object), hash_hexes, valid_indices

    def get_hash_bits(self) -> int:
        """Return the number of bits in the hash."""
        return self.hash_bits

    def get_hash_size(self) -> int:
        """Return the hash size parameter."""
        return self.hash_size

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(hash_size={self.hash_size}, bits={self.hash_bits})"
