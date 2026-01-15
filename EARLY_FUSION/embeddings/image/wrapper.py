"""
Image Encoder Wrapper

Thin wrapper around CO-IMAGE CLIP encoder for M1 Early Fusion.
Provides a consistent interface for image embedding generation.
"""

import sys
from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import logging

# Add parent directory to path for CO-IMAGE imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

logger = logging.getLogger(__name__)


class ImageEncoderWrapper:
    """
    Wrapper around CO-IMAGE CLIP encoder.

    Provides a consistent interface for image embedding generation
    in the M1 Early Fusion pipeline.
    """

    def __init__(
        self,
        encoder_type: str = 'clip',
        model_name: str = 'ViT-L/14',
        pretrained: str = 'openai',
        device: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Initialize image encoder wrapper.

        Args:
            encoder_type: Type of encoder ('clip' or 'dinov2')
            model_name: Model variant name
            pretrained: Pretrained weights identifier
            device: Device to run on (auto-detect if None)
            batch_size: Batch size for encoding
        """
        self.encoder_type = encoder_type.lower()
        self.model_name = model_name
        self.batch_size = batch_size

        if self.encoder_type == 'clip':
            try:
                from CO_IMAGE.embeddings.image.CLIP.encoder import CLIPImageEncoder
                self.encoder = CLIPImageEncoder(
                    model_name=model_name,
                    pretrained=pretrained,
                    device=device,
                    batch_size=batch_size
                )
            except ImportError as e:
                logger.error(f"Could not import CO-IMAGE CLIP encoder: {e}")
                raise ImportError(
                    "CO-IMAGE CLIP encoder not available. "
                    "Please ensure CO-IMAGE is installed."
                )

        elif self.encoder_type == 'dinov2':
            try:
                from CO_IMAGE.embeddings.image.DINOv2.encoder import DINOv2ImageEncoder
                self.encoder = DINOv2ImageEncoder(
                    model_name=model_name,
                    device=device,
                    batch_size=batch_size
                )
            except ImportError as e:
                logger.error(f"Could not import CO-IMAGE DINOv2 encoder: {e}")
                raise ImportError(
                    "CO-IMAGE DINOv2 encoder not available. "
                    "Please ensure CO-IMAGE is installed."
                )

        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        self.embedding_dim = self.encoder.get_embedding_dim()
        logger.info(
            f"Initialized {encoder_type.upper()} encoder: "
            f"{model_name}, dim={self.embedding_dim}"
        )

    def encode_images(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: Optional[int] = None,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode a list of images into embeddings.

        Args:
            image_paths: List of paths to image files
            batch_size: Batch size for processing
            normalize: Whether to L2-normalize embeddings

        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
        """
        return self.encoder.encode_images(
            image_paths,
            batch_size=batch_size,
            normalize=normalize
        )

    def encode_single(
        self,
        image_path: Union[str, Path],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode a single image into an embedding.

        Args:
            image_path: Path to image file
            normalize: Whether to L2-normalize embedding

        Returns:
            numpy array of shape (embedding_dim,) with float32 embedding
        """
        return self.encoder.encode_single(image_path, normalize=normalize)

    def get_embedding_dim(self) -> int:
        """Get the dimension of embeddings produced by this encoder."""
        return self.embedding_dim
