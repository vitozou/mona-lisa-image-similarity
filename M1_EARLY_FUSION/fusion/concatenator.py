"""
Early Fusion Concatenator

Combines image and text embeddings into a unified representation
via concatenation and normalization.
"""

import numpy as np
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class EarlyFusionConcatenator:
    """
    Concatenates image and text embeddings for early fusion.

    Pipeline:
    1. Per-modality L2 normalization (optional)
    2. Concatenation [img_emb || text_emb]
    3. Final L2 normalization
    """

    def __init__(
        self,
        image_dim: int = 768,
        text_dim: int = 768,
        normalize_modalities: bool = True,
        normalize_fused: bool = True
    ):
        """
        Initialize fusion concatenator.

        Args:
            image_dim: Dimension of image embeddings
            text_dim: Dimension of text embeddings
            normalize_modalities: L2-normalize each modality before concatenation
            normalize_fused: L2-normalize after concatenation
        """
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.fused_dim = image_dim + text_dim
        self.normalize_modalities = normalize_modalities
        self.normalize_fused = normalize_fused

    def _l2_normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """L2-normalize embeddings along last axis."""
        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
        # Avoid division by zero
        norms = np.maximum(norms, 1e-12)
        return embeddings / norms

    def fuse(
        self,
        image_emb: np.ndarray,
        text_emb: np.ndarray,
        missing_text_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Fuse image and text embeddings.

        Args:
            image_emb: Image embeddings, shape (N, image_dim)
            text_emb: Text embeddings, shape (N, text_dim)
            missing_text_mask: Optional boolean mask where True = missing text
                              These will have zero vectors for text

        Returns:
            Fused embeddings, shape (N, fused_dim)
        """
        if image_emb.shape[0] != text_emb.shape[0]:
            raise ValueError(
                f"Batch size mismatch: image {image_emb.shape[0]}, "
                f"text {text_emb.shape[0]}"
            )

        if image_emb.shape[1] != self.image_dim:
            raise ValueError(
                f"Image dimension mismatch: expected {self.image_dim}, "
                f"got {image_emb.shape[1]}"
            )

        if text_emb.shape[1] != self.text_dim:
            raise ValueError(
                f"Text dimension mismatch: expected {self.text_dim}, "
                f"got {text_emb.shape[1]}"
            )

        # Copy to avoid modifying inputs
        image_emb = image_emb.copy()
        text_emb = text_emb.copy()

        # Apply missing text mask (set to zeros)
        if missing_text_mask is not None:
            text_emb[missing_text_mask] = 0.0

        # Step 1: Per-modality normalization
        if self.normalize_modalities:
            # Only normalize non-zero embeddings for text
            if missing_text_mask is not None:
                valid_mask = ~missing_text_mask
                if valid_mask.any():
                    text_emb[valid_mask] = self._l2_normalize(text_emb[valid_mask])
            else:
                text_emb = self._l2_normalize(text_emb)

            image_emb = self._l2_normalize(image_emb)

        # Step 2: Concatenate
        fused = np.concatenate([image_emb, text_emb], axis=1)

        # Step 3: Final normalization
        if self.normalize_fused:
            fused = self._l2_normalize(fused)

        logger.debug(f"Fused {len(fused)} embeddings: shape {fused.shape}")

        return fused.astype(np.float32)

    def fuse_single(
        self,
        image_emb: np.ndarray,
        text_emb: np.ndarray,
        is_text_missing: bool = False
    ) -> np.ndarray:
        """
        Fuse a single pair of embeddings.

        Args:
            image_emb: Image embedding, shape (image_dim,)
            text_emb: Text embedding, shape (text_dim,)
            is_text_missing: Whether text is missing

        Returns:
            Fused embedding, shape (fused_dim,)
        """
        # Add batch dimension
        image_batch = image_emb.reshape(1, -1)
        text_batch = text_emb.reshape(1, -1)
        mask = np.array([is_text_missing]) if is_text_missing else None

        # Fuse
        fused = self.fuse(image_batch, text_batch, mask)

        return fused[0]

    def get_fused_dim(self) -> int:
        """Get the dimension of fused embeddings."""
        return self.fused_dim
