"""
Missing Modality Handler

Handles posts with missing or minimal text content
by applying the appropriate strategy (zero vector, skip, etc.).
"""

import numpy as np
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class MissingModalityHandler:
    """
    Handle missing modalities in early fusion.

    Strategies:
    - 'zero': Replace missing text with zero vector (default)
    - 'skip': Skip posts with missing modalities entirely
    """

    def __init__(
        self,
        strategy: str = 'zero',
        min_text_length: int = 3,
        min_text_tokens: int = 2
    ):
        """
        Initialize missing modality handler.

        Args:
            strategy: How to handle missing text
                - 'zero': Replace with zero vector
                - 'skip': Exclude from dataset
            min_text_length: Minimum character length for valid text
            min_text_tokens: Minimum token count for valid text
        """
        if strategy not in ('zero', 'skip'):
            raise ValueError(f"Unknown strategy: {strategy}. Use 'zero' or 'skip'.")

        self.strategy = strategy
        self.min_text_length = min_text_length
        self.min_text_tokens = min_text_tokens

    def is_text_missing(self, text: str) -> bool:
        """
        Check if a single text should be treated as missing.

        Args:
            text: Text to check

        Returns:
            True if text should be treated as missing
        """
        if text is None or not isinstance(text, str):
            return True

        text = text.strip()

        # Check if empty
        if not text:
            return True

        # Check minimum length
        if len(text) < self.min_text_length:
            return True

        # Check minimum tokens
        tokens = text.split()
        if len(tokens) < self.min_text_tokens:
            return True

        return False

    def identify_missing(
        self,
        texts: List[str],
        preprocessed: bool = False
    ) -> np.ndarray:
        """
        Identify which texts should be treated as missing.

        Args:
            texts: List of text strings
            preprocessed: Whether texts are already preprocessed

        Returns:
            Boolean mask where True = missing text
        """
        missing_mask = np.array([
            self.is_text_missing(text)
            for text in texts
        ])

        num_missing = missing_mask.sum()
        if num_missing > 0:
            logger.info(
                f"Identified {num_missing}/{len(texts)} texts as missing "
                f"({num_missing/len(texts)*100:.1f}%)"
            )

        return missing_mask

    def apply_zero_strategy(
        self,
        text_embeddings: np.ndarray,
        missing_mask: np.ndarray
    ) -> np.ndarray:
        """
        Apply zero vector for missing texts.

        Args:
            text_embeddings: Text embeddings, shape (N, dim)
            missing_mask: Boolean mask, shape (N,)

        Returns:
            Embeddings with zeros for missing texts
        """
        result = text_embeddings.copy()
        result[missing_mask] = 0.0
        return result

    def apply_skip_strategy(
        self,
        image_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
        missing_mask: np.ndarray,
        metadata: Optional[List[dict]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[List[dict]]]:
        """
        Skip posts with missing text entirely.

        Args:
            image_embeddings: Image embeddings, shape (N, img_dim)
            text_embeddings: Text embeddings, shape (N, text_dim)
            missing_mask: Boolean mask, shape (N,)
            metadata: Optional list of metadata dicts

        Returns:
            Tuple of (filtered_image_emb, filtered_text_emb, valid_indices, filtered_metadata)
        """
        valid_mask = ~missing_mask
        valid_indices = np.where(valid_mask)[0]

        filtered_image = image_embeddings[valid_mask]
        filtered_text = text_embeddings[valid_mask]

        filtered_metadata = None
        if metadata is not None:
            filtered_metadata = [metadata[i] for i in valid_indices]

        num_skipped = missing_mask.sum()
        logger.info(
            f"Skipped {num_skipped}/{len(missing_mask)} posts with missing text"
        )

        return filtered_image, filtered_text, valid_indices, filtered_metadata

    def apply_strategy(
        self,
        image_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
        missing_mask: np.ndarray,
        metadata: Optional[List[dict]] = None
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[List[dict]]]:
        """
        Apply the configured missing modality strategy.

        Args:
            image_embeddings: Image embeddings, shape (N, img_dim)
            text_embeddings: Text embeddings, shape (N, text_dim)
            missing_mask: Boolean mask for missing text
            metadata: Optional list of metadata dicts

        Returns:
            Tuple of:
            - processed_image_embeddings
            - processed_text_embeddings
            - valid_indices (None for 'zero' strategy, indices for 'skip')
            - processed_metadata (None for 'zero' strategy, filtered for 'skip')
        """
        if self.strategy == 'zero':
            processed_text = self.apply_zero_strategy(text_embeddings, missing_mask)
            return image_embeddings, processed_text, None, metadata

        elif self.strategy == 'skip':
            img, txt, indices, meta = self.apply_skip_strategy(
                image_embeddings, text_embeddings, missing_mask, metadata
            )
            return img, txt, indices, meta

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def get_statistics(
        self,
        texts: List[str]
    ) -> dict:
        """
        Get statistics about missing text in the dataset.

        Args:
            texts: List of text strings

        Returns:
            Dictionary with statistics
        """
        missing_mask = self.identify_missing(texts)

        return {
            'total': len(texts),
            'missing': int(missing_mask.sum()),
            'valid': int((~missing_mask).sum()),
            'missing_ratio': float(missing_mask.sum() / len(texts)) if texts else 0.0,
            'strategy': self.strategy,
            'min_text_length': self.min_text_length,
            'min_text_tokens': self.min_text_tokens
        }
