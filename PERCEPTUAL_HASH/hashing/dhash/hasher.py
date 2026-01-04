"""
Difference Hash (dHash) implementation.

dHash computes the hash based on the gradient direction between adjacent pixels.
It's robust to:
- Brightness changes
- Contrast adjustments
- Gamma correction
"""

from PIL import Image
import imagehash

from ..base_hasher import BaseHasher


class DifferenceHasher(BaseHasher):
    """
    Gradient-based difference hashing (dHash).

    This algorithm:
    1. Reduces the image to (hash_size+1) x hash_size
    2. Converts to grayscale
    3. Computes the difference between adjacent horizontal pixels
    4. Sets bits based on whether each difference is positive or negative

    Best for: Detecting duplicates with brightness/contrast changes.
    """

    @property
    def algorithm_name(self) -> str:
        return "dhash"

    def _compute_hash(self, image: Image.Image) -> imagehash.ImageHash:
        """
        Compute difference hash using horizontal gradients.

        Args:
            image: PIL Image object (RGB mode)

        Returns:
            ImageHash object
        """
        return imagehash.dhash(image, hash_size=self.hash_size)
