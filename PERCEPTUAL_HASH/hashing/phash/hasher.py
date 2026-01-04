"""
Perceptual Hash (pHash) implementation.

pHash uses DCT (Discrete Cosine Transform) to create a hash based on
the frequency content of the image. It's robust to:
- Resizing
- Minor color adjustments
- Compression artifacts
"""

from PIL import Image
import imagehash

from ..base_hasher import BaseHasher


class PerceptualHasher(BaseHasher):
    """
    DCT-based perceptual hashing (pHash).

    This algorithm:
    1. Reduces the image to a small size (e.g., 32x32)
    2. Converts to grayscale
    3. Applies DCT to get frequency components
    4. Keeps only the top-left (low frequency) DCT coefficients
    5. Computes the median and sets bits based on whether each value is above/below median

    Best for: General-purpose near-duplicate detection, robust to resizing and minor edits.
    """

    @property
    def algorithm_name(self) -> str:
        return "phash"

    def _compute_hash(self, image: Image.Image) -> imagehash.ImageHash:
        """
        Compute perceptual hash using DCT.

        Args:
            image: PIL Image object (RGB mode)

        Returns:
            ImageHash object
        """
        return imagehash.phash(image, hash_size=self.hash_size)
