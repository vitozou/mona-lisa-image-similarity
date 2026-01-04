"""
Average Hash (aHash) implementation.

aHash is the simplest perceptual hashing algorithm. It computes the hash
based on whether each pixel is above or below the average pixel value.
It's the fastest but least robust algorithm.
"""

from PIL import Image
import imagehash

from ..base_hasher import BaseHasher


class AverageHasher(BaseHasher):
    """
    Average-based hashing (aHash).

    This algorithm:
    1. Reduces the image to hash_size x hash_size
    2. Converts to grayscale
    3. Computes the average pixel value
    4. Sets bits based on whether each pixel is above or below average

    Best for: Fast, simple duplicate detection. Less robust than pHash/dHash.
    """

    @property
    def algorithm_name(self) -> str:
        return "ahash"

    def _compute_hash(self, image: Image.Image) -> imagehash.ImageHash:
        """
        Compute average hash.

        Args:
            image: PIL Image object (RGB mode)

        Returns:
            ImageHash object
        """
        return imagehash.average_hash(image, hash_size=self.hash_size)
