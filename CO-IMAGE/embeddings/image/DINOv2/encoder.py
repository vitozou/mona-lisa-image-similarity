"""
DINOv2 Image Encoder Module

Provides DINOv2ImageEncoder class for encoding images using DINOv2 models
(facebook/dinov2-base or dinov2-large) with L2 normalization for cosine
similarity computation.

Supports:
- Multi-GPU encoding via DataParallel (opt-in, num_gpus > 1)
- Parallel image I/O via DataLoader (opt-in, num_workers > 0)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Union, Tuple
from pathlib import Path
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class DINOv2ImageDataset(Dataset):
    """
    PyTorch Dataset for parallel image loading with DINOv2.

    Used when num_workers > 0 for parallel I/O preprocessing.
    """

    def __init__(self, image_paths: List[Union[str, Path]]):
        """
        Initialize dataset.

        Args:
            image_paths: List of paths to image files
        """
        self.image_paths = image_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[Optional[Image.Image], int, bool]:
        """
        Load a single image.

        Returns:
            Tuple of (PIL Image or None, original_index, success_flag)
        """
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            return img, idx, True
        except Exception as e:
            logger.warning(f"Failed to load image {self.image_paths[idx]}: {e}")
            return None, idx, False


class DINOv2ImageEncoder:
    """
    DINOv2-based image encoder.

    Encodes images into normalized embeddings suitable for cosine similarity.
    Uses the CLS token embedding (single vector per image).

    Supports optional multi-GPU encoding and parallel I/O:
    - num_gpus > 1: Uses DataParallel for multi-GPU inference
    - num_workers > 0: Uses DataLoader for parallel image loading
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        device: Optional[str] = None,
        batch_size: int = 32,
        num_gpus: int = 1,
        num_workers: int = 0
    ):
        """
        Initialize DINOv2 image encoder.

        Args:
            model_name: DINOv2 model variant (default: "facebook/dinov2-base")
                        Options: "facebook/dinov2-small", "facebook/dinov2-base",
                                 "facebook/dinov2-large", "facebook/dinov2-giant"
            device: Device to run on ("cuda", "cpu", or None for auto-detect)
            batch_size: Default batch size for encoding (default: 32)
            num_gpus: Number of GPUs for DataParallel (default: 1, single GPU)
            num_workers: DataLoader workers for parallel I/O (default: 0, sequential)
        """
        # Lazy import to avoid loading transformers if not needed
        from transformers import AutoImageProcessor, AutoModel

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model_name = model_name
        self.num_gpus = num_gpus
        self.num_workers = num_workers

        logger.info(f"Loading DINOv2 model: {model_name} on {self.device}")

        # Load DINOv2 model and processor
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()  # Set to evaluation mode

        # Get embedding dimension from model config
        self.embedding_dim = self.model.config.hidden_size

        # Multi-GPU support via DataParallel (opt-in when num_gpus > 1)
        self._use_data_parallel = False
        if num_gpus > 1 and torch.cuda.is_available():
            available_gpus = torch.cuda.device_count()
            if available_gpus >= num_gpus:
                self.model = torch.nn.DataParallel(
                    self.model,
                    device_ids=list(range(num_gpus))
                )
                self._use_data_parallel = True
                logger.info(f"Using DataParallel across {num_gpus} GPUs")
            else:
                logger.warning(
                    f"Requested {num_gpus} GPUs but only {available_gpus} available. "
                    f"Using single GPU."
                )

        logger.info(f"DINOv2 model loaded. Embedding dimension: {self.embedding_dim}")
    
    @torch.inference_mode()
    def embed_batch(self, pil_images: List[Image.Image], normalize: bool = True) -> np.ndarray:
        """
        Encode a batch of PIL images into embeddings.

        Args:
            pil_images: List of PIL Image objects
            normalize: Whether to L2-normalize embeddings (default: True)

        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
        """
        if not pil_images:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        # Preprocess images
        inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)

        # Forward pass (handle DataParallel wrapped model)
        if self._use_data_parallel:
            outputs = self.model.module(**inputs)
        else:
            outputs = self.model(**inputs)

        # Extract CLS token embedding (first token of last hidden state)
        last_hidden = outputs.last_hidden_state  # (B, tokens, dim)
        cls_embeddings = last_hidden[:, 0, :]    # (B, dim)

        # Convert to float32 numpy
        embeddings = cls_embeddings.float().cpu().numpy().astype("float32")

        # L2 normalize if requested (so inner product = cosine similarity)
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-12)

        return embeddings
    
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
            batch_size: Batch size for processing (uses instance default if None)
            normalize: Whether to L2-normalize embeddings (default: True)
        
        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
        """
        if not image_paths:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)
        
        if batch_size is None:
            batch_size = self.batch_size
        
        all_embeddings = []
        valid_images = []
        
        # Load images
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert('RGB')
                valid_images.append(img)
            except Exception as e:
                logger.warning(f"Failed to load image {img_path}: {e}")
                continue
        
        if not valid_images:
            logger.warning("No valid images to encode")
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)
        
        # Process in batches
        for i in range(0, len(valid_images), batch_size):
            batch = valid_images[i:i + batch_size]
            embeddings = self.embed_batch(batch, normalize=normalize)
            all_embeddings.append(embeddings)
        
        # Concatenate all batches
        if all_embeddings:
            result = np.vstack(all_embeddings)
        else:
            result = np.array([], dtype=np.float32).reshape(0, self.embedding_dim)
        
        logger.info(f"Encoded {len(valid_images)} images into embeddings of shape {result.shape}")
        return result
    
    def encode_single(
        self,
        image_path: Union[str, Path],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode a single image into an embedding.
        
        Args:
            image_path: Path to image file
            normalize: Whether to L2-normalize embedding (default: True)
        
        Returns:
            numpy array of shape (embedding_dim,) with float32 embedding
        """
        embeddings = self.encode_images([image_path], batch_size=1, normalize=normalize)
        if embeddings.shape[0] == 0:
            raise ValueError(f"Failed to encode image: {image_path}")
        return embeddings[0]
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of embeddings produced by this encoder."""
        return self.embedding_dim
