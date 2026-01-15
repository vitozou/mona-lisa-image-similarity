"""
Unified CLIP Encoder for Cross-Modal Embeddings

Encodes both images and text into CLIP's shared embedding space.
This enables cross-modal similarity detection where User A's image
can match User B's text because both are in the same 768-dim space.
"""

import numpy as np
import torch
from pathlib import Path
from typing import List, Optional, Union
import logging

from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


class UnifiedCLIPEncoder:
    """
    Unified CLIP encoder for both images and text.

    Unlike M1/M2 which use separate encoders (CLIP for images, BERTweet for text),
    M3 uses CLIP for both modalities, placing them in the same embedding space.

    This enables cross-modal similarity: an image of a protest can match
    text about "joining the march" because both are semantically aligned.
    """

    def __init__(
        self,
        model_name: str = 'ViT-L/14',
        pretrained: str = 'openai',
        device: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Initialize the unified CLIP encoder.

        Args:
            model_name: CLIP model variant (ViT-L/14, ViT-B/32, etc.)
            pretrained: Pretrained weights ('openai', 'laion2b_s32b_b82k', etc.)
            device: Device to run on ("cuda", "cpu", or None for auto-detect)
            batch_size: Default batch size for encoding
        """
        try:
            import open_clip
        except ImportError:
            raise ImportError(
                "open_clip not installed. "
                "Install with: pip install open-clip-torch"
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model_name = model_name
        self.pretrained = pretrained

        logger.info(f"Loading CLIP model: {model_name} ({pretrained}) on {self.device}")

        # Load CLIP model, preprocessing, and tokenizer
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.model.eval()

        # Get embedding dimension from the model
        self.embedding_dim = self.model.visual.output_dim

        logger.info(f"CLIP model loaded. Embedding dimension: {self.embedding_dim}")
        logger.info("Both images and text will be encoded into the SAME space!")

    def encode_images(
        self,
        image_paths: List[str],
        batch_size: Optional[int] = None,
        normalize: bool = True,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode images into CLIP embedding space.

        Args:
            image_paths: List of paths to image files
            batch_size: Batch size for processing (uses instance default if None)
            normalize: Whether to L2-normalize embeddings (default: True)
            show_progress: Whether to show progress bar

        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
        """
        if not image_paths:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        if batch_size is None:
            batch_size = self.batch_size

        all_embeddings = []

        # Create iterator
        if show_progress:
            iterator = tqdm(
                range(0, len(image_paths), batch_size),
                desc="Encoding images (CLIP)",
                total=(len(image_paths) + batch_size - 1) // batch_size
            )
        else:
            iterator = range(0, len(image_paths), batch_size)

        with torch.no_grad():
            for i in iterator:
                batch_paths = image_paths[i:i + batch_size]

                # Load and preprocess images
                batch_images = []
                for path in batch_paths:
                    try:
                        img = Image.open(path).convert('RGB')
                        img_tensor = self.preprocess(img)
                        batch_images.append(img_tensor)
                    except Exception as e:
                        logger.warning(f"Error loading image {path}: {e}")
                        # Use zero tensor as placeholder
                        batch_images.append(torch.zeros(3, 224, 224))

                # Stack into batch tensor
                batch_tensor = torch.stack(batch_images).to(self.device)

                # Encode with CLIP
                image_features = self.model.encode_image(batch_tensor)

                # L2 normalize if requested
                if normalize:
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # Convert to numpy
                batch_embeddings = image_features.cpu().numpy().astype(np.float32)
                all_embeddings.append(batch_embeddings)

        # Concatenate all batches
        if all_embeddings:
            result = np.vstack(all_embeddings)
        else:
            result = np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        logger.info(f"Encoded {len(image_paths)} images into {result.shape} embeddings")
        return result

    def encode_texts(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        normalize: bool = True,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode texts into CLIP embedding space (SAME space as images!).

        Note: CLIP has a 77 token limit. Longer texts will be truncated.

        Args:
            texts: List of text strings to encode
            batch_size: Batch size for processing (uses instance default if None)
            normalize: Whether to L2-normalize embeddings (default: True)
            show_progress: Whether to show progress bar

        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
        """
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        if batch_size is None:
            batch_size = self.batch_size

        all_embeddings = []

        # Create iterator
        if show_progress:
            iterator = tqdm(
                range(0, len(texts), batch_size),
                desc="Encoding texts (CLIP)",
                total=(len(texts) + batch_size - 1) // batch_size
            )
        else:
            iterator = range(0, len(texts), batch_size)

        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]

                # Handle empty texts
                batch_texts = [t if t and t.strip() else " " for t in batch_texts]

                # Tokenize with CLIP tokenizer (77 token limit)
                text_tokens = self.tokenizer(batch_texts).to(self.device)

                # Encode with CLIP
                text_features = self.model.encode_text(text_tokens)

                # L2 normalize if requested
                if normalize:
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                # Convert to numpy
                batch_embeddings = text_features.cpu().numpy().astype(np.float32)
                all_embeddings.append(batch_embeddings)

        # Concatenate all batches
        if all_embeddings:
            result = np.vstack(all_embeddings)
        else:
            result = np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        logger.info(f"Encoded {len(texts)} texts into {result.shape} embeddings")
        return result

    def encode_single_image(
        self,
        image_path: str,
        normalize: bool = True
    ) -> np.ndarray:
        """Encode a single image."""
        embeddings = self.encode_images([image_path], batch_size=1, normalize=normalize)
        return embeddings[0]

    def encode_single_text(
        self,
        text: str,
        normalize: bool = True
    ) -> np.ndarray:
        """Encode a single text."""
        embeddings = self.encode_texts([text], batch_size=1, normalize=normalize)
        return embeddings[0]

    def compute_similarity(
        self,
        embedding_a: np.ndarray,
        embedding_b: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Works for any combination: image-image, text-text, or image-text!

        Args:
            embedding_a: First embedding (normalized)
            embedding_b: Second embedding (normalized)

        Returns:
            Cosine similarity score
        """
        return float(np.dot(embedding_a, embedding_b))

    def get_embedding_dim(self) -> int:
        """Get the dimension of embeddings produced by this encoder."""
        return self.embedding_dim

    def get_zero_embedding(self) -> np.ndarray:
        """Get a zero embedding vector (for missing content)."""
        return np.zeros(self.embedding_dim, dtype=np.float32)


def demo_cross_modal_similarity():
    """
    Demonstrate cross-modal similarity with CLIP.

    This shows that semantically related images and text
    have higher similarity than unrelated pairs.
    """
    print("=" * 60)
    print("CLIP Cross-Modal Similarity Demo")
    print("=" * 60)

    encoder = UnifiedCLIPEncoder()

    # Example texts
    texts = [
        "A photo of a cat sitting on a couch",
        "A beautiful sunset over the ocean",
        "A person playing basketball",
    ]

    # Encode texts
    text_embeddings = encoder.encode_texts(texts)

    print("\nText embeddings shape:", text_embeddings.shape)
    print("All embeddings are in the SAME 768-dim space!")
    print("\nTo test cross-modal: encode an image and compute similarity with texts.")
    print("Semantically related image-text pairs will have higher similarity.")


if __name__ == '__main__':
    demo_cross_modal_similarity()
