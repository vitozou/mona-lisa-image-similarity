"""
CLIP Image Encoder Module

Provides CLIPImageEncoder class for encoding images using CLIP ViT-L/14 model
with L2 normalization for cosine similarity computation.

Supports:
- Multi-GPU encoding via DataParallel (opt-in, num_gpus > 1)
- Parallel image I/O via DataLoader (opt-in, num_workers > 0)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Union, Tuple
from pathlib import Path
import open_clip
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class ImageDataset(Dataset):
    """
    PyTorch Dataset for parallel image loading.

    Used when num_workers > 0 for parallel I/O preprocessing.
    """

    def __init__(self, image_paths: List[Union[str, Path]], preprocess):
        """
        Initialize dataset.

        Args:
            image_paths: List of paths to image files
            preprocess: CLIP preprocessing transform
        """
        self.image_paths = image_paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[Optional[torch.Tensor], int, bool]:
        """
        Load and preprocess a single image.

        Returns:
            Tuple of (preprocessed_tensor or None, original_index, success_flag)
        """
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            tensor = self.preprocess(img)
            return tensor, idx, True
        except Exception as e:
            logger.warning(f"Failed to load image {self.image_paths[idx]}: {e}")
            return None, idx, False


class CLIPImageEncoder:
    """
    CLIP-based image encoder using ViT-L/14 model.

    Encodes images into normalized embeddings suitable for cosine similarity.

    Supports optional multi-GPU encoding and parallel I/O:
    - num_gpus > 1: Uses DataParallel for multi-GPU inference
    - num_workers > 0: Uses DataLoader for parallel image loading
    """

    def __init__(
        self,
        model_name: str = "ViT-L/14",
        pretrained: str = "openai",
        device: Optional[str] = None,
        batch_size: int = 32,
        num_gpus: int = 1,
        num_workers: int = 0
    ):
        """
        Initialize CLIP image encoder.

        Args:
            model_name: CLIP model variant (default: "ViT-L/14")
            pretrained: Pretrained weights identifier (default: "openai")
            device: Device to run on ("cuda", "cpu", or None for auto-detect)
            batch_size: Default batch size for encoding (default: 32)
            num_gpus: Number of GPUs for DataParallel (default: 1, single GPU)
            num_workers: DataLoader workers for parallel I/O (default: 0, sequential)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model_name = model_name
        self.num_gpus = num_gpus
        self.num_workers = num_workers

        logger.info(f"Loading CLIP model: {model_name} ({pretrained}) on {self.device}")

        # Load CLIP model and preprocessing
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device
        )

        self.model.eval()  # Set to evaluation mode

        # Get embedding dimension before potential DataParallel wrapping
        self.embedding_dim = self.model.visual.output_dim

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

        logger.info(f"CLIP model loaded. Embedding dimension: {self.embedding_dim}")
    
    def encode_images(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: Optional[int] = None,
        normalize: bool = True,
        num_workers: Optional[int] = None
    ) -> np.ndarray:
        """
        Encode a list of images into embeddings.

        Args:
            image_paths: List of paths to image files
            batch_size: Batch size for processing (uses instance default if None)
            normalize: Whether to L2-normalize embeddings (default: True)
            num_workers: DataLoader workers (uses instance default if None)

        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
        """
        if not image_paths:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        if batch_size is None:
            batch_size = self.batch_size

        if num_workers is None:
            num_workers = self.num_workers

        # Use parallel DataLoader when num_workers > 0
        if num_workers > 0:
            return self._encode_images_parallel(
                image_paths, batch_size, normalize, num_workers
            )

        # Default: Sequential loading (original behavior)
        return self._encode_images_sequential(image_paths, batch_size, normalize)

    def _encode_images_sequential(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: int,
        normalize: bool
    ) -> np.ndarray:
        """
        Original sequential image encoding (backward compatible).

        Loads images one-by-one then processes in batches.
        """
        all_embeddings = []
        valid_paths = []

        # Load and preprocess images sequentially
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.preprocess(img).unsqueeze(0)
                valid_paths.append((img_path, img_tensor))
            except Exception as e:
                logger.warning(f"Failed to load image {img_path}: {e}")
                continue

        if not valid_paths:
            logger.warning("No valid images to encode")
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        # Process in batches
        with torch.no_grad():
            for i in range(0, len(valid_paths), batch_size):
                batch = valid_paths[i:i + batch_size]
                batch_tensors = torch.cat([tensor for _, tensor in batch], dim=0)
                batch_tensors = batch_tensors.to(self.device)

                # Encode images (handle DataParallel wrapped model)
                if self._use_data_parallel:
                    image_features = self.model.module.encode_image(batch_tensors)
                else:
                    image_features = self.model.encode_image(batch_tensors)

                # L2 normalize if requested
                if normalize:
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # Convert to numpy and store
                embeddings = image_features.cpu().numpy().astype(np.float32)
                all_embeddings.append(embeddings)

        # Concatenate all batches
        if all_embeddings:
            result = np.vstack(all_embeddings)
        else:
            result = np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        logger.info(f"Encoded {len(valid_paths)} images into embeddings of shape {result.shape}")
        return result

    def _encode_images_parallel(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: int,
        normalize: bool,
        num_workers: int
    ) -> np.ndarray:
        """
        Parallel image encoding using DataLoader.

        Uses multiple workers for parallel image I/O preprocessing.
        """
        # Custom collate function to handle failed loads
        def collate_fn(batch):
            tensors = []
            indices = []
            for tensor, idx, success in batch:
                if success and tensor is not None:
                    tensors.append(tensor)
                    indices.append(idx)
            if not tensors:
                return None, []
            return torch.stack(tensors), indices

        # Create dataset and dataloader
        dataset = ImageDataset(image_paths, self.preprocess)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True if self.device.type == 'cuda' else False
        )

        all_embeddings = []
        total_processed = 0

        with torch.no_grad():
            for batch_tensors, batch_indices in dataloader:
                if batch_tensors is None or len(batch_indices) == 0:
                    continue

                batch_tensors = batch_tensors.to(self.device)

                # Encode images (handle DataParallel wrapped model)
                if self._use_data_parallel:
                    image_features = self.model.module.encode_image(batch_tensors)
                else:
                    image_features = self.model.encode_image(batch_tensors)

                # L2 normalize if requested
                if normalize:
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # Convert to numpy and store
                embeddings = image_features.cpu().numpy().astype(np.float32)
                all_embeddings.append(embeddings)
                total_processed += len(batch_indices)

        # Concatenate all batches
        if all_embeddings:
            result = np.vstack(all_embeddings)
        else:
            result = np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        logger.info(f"Encoded {total_processed} images into embeddings of shape {result.shape}")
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

