"""
CLIP Image Encoder Module

Provides CLIPImageEncoder class for encoding images using CLIP ViT-L/14 model
with L2 normalization for cosine similarity computation.
"""

import numpy as np
import torch
from typing import List, Optional, Union
from pathlib import Path
import open_clip
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class CLIPImageEncoder:
    """
    CLIP-based image encoder using ViT-L/14 model.
    
    Encodes images into normalized embeddings suitable for cosine similarity.
    """
    
    def __init__(
        self,
        model_name: str = "ViT-L/14",
        pretrained: str = "openai",
        device: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Initialize CLIP image encoder.
        
        Args:
            model_name: CLIP model variant (default: "ViT-L/14")
            pretrained: Pretrained weights identifier (default: "openai")
            device: Device to run on ("cuda", "cpu", or None for auto-detect)
            batch_size: Default batch size for encoding
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model_name = model_name
        
        logger.info(f"Loading CLIP model: {model_name} ({pretrained}) on {self.device}")
        
        # Load CLIP model and preprocessing
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device
        )
        
        self.model.eval()  # Set to evaluation mode
        
        # Get embedding dimension
        self.embedding_dim = self.model.visual.output_dim
        
        logger.info(f"CLIP model loaded. Embedding dimension: {self.embedding_dim}")
    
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
        valid_paths = []
        
        # Load and preprocess images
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
                
                # Encode images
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

