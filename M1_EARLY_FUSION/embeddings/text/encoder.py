"""
BERTweet Text Encoder Module

Provides BERTweetEncoder class for encoding social media text using
BERTweet model with L2 normalization for cosine similarity computation.
"""

import numpy as np
import torch
from typing import List, Optional, Union
import logging

logger = logging.getLogger(__name__)


class BERTweetEncoder:
    """
    BERTweet-based text encoder for Twitter/social media text.

    Encodes text into normalized embeddings suitable for cosine similarity.
    Uses vinai/bertweet-base by default (trained on 850M English tweets).
    """

    # Supported models
    SUPPORTED_MODELS = {
        'bertweet': 'vinai/bertweet-base',
        'bertweet-large': 'vinai/bertweet-large',
        'twhin-bert': 'Twitter/twhin-bert-base',
        'sentence-bert': 'sentence-transformers/all-mpnet-base-v2',
    }

    def __init__(
        self,
        model_name: str = 'vinai/bertweet-base',
        device: Optional[str] = None,
        batch_size: int = 64,
        pooling: str = 'cls',
        max_length: int = 128
    ):
        """
        Initialize BERTweet text encoder.

        Args:
            model_name: Model identifier or path. Can be:
                - Full HuggingFace path (e.g., 'vinai/bertweet-base')
                - Short name (e.g., 'bertweet', 'twhin-bert')
            device: Device to run on ("cuda", "cpu", or None for auto-detect)
            batch_size: Default batch size for encoding
            pooling: Pooling strategy ('cls', 'mean', or 'max')
            max_length: Maximum sequence length for tokenization
        """
        # Resolve model name
        if model_name in self.SUPPORTED_MODELS:
            model_name = self.SUPPORTED_MODELS[model_name]

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model_name = model_name
        self.pooling = pooling
        self.max_length = max_length

        logger.info(f"Loading text model: {model_name} on {self.device}")

        # Import transformers
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers not installed. "
                "Install with: pip install transformers"
            )

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # Get embedding dimension
        self.embedding_dim = self.model.config.hidden_size

        logger.info(f"Text model loaded. Embedding dimension: {self.embedding_dim}")

    def _pool_embeddings(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Pool token embeddings to get sentence embedding.

        Args:
            hidden_states: Token embeddings (batch_size, seq_len, hidden_dim)
            attention_mask: Attention mask (batch_size, seq_len)

        Returns:
            Pooled embeddings (batch_size, hidden_dim)
        """
        if self.pooling == 'cls':
            # Use [CLS] token embedding (first token)
            return hidden_states[:, 0]

        elif self.pooling == 'mean':
            # Mean pooling with attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask

        elif self.pooling == 'max':
            # Max pooling with attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size())
            hidden_states[mask_expanded == 0] = -1e9
            return torch.max(hidden_states, dim=1)[0]

        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")

    def encode_texts(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        normalize: bool = True,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode a list of texts into embeddings.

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
            try:
                from tqdm import tqdm
                iterator = tqdm(
                    range(0, len(texts), batch_size),
                    desc="Encoding texts",
                    total=(len(texts) + batch_size - 1) // batch_size
                )
            except ImportError:
                iterator = range(0, len(texts), batch_size)
        else:
            iterator = range(0, len(texts), batch_size)

        # Process in batches
        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]

                # Handle empty texts
                batch_texts = [t if t and t.strip() else " " for t in batch_texts]

                # Tokenize
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt'
                )

                # Move to device
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)

                # Get model output
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                # Pool to get sentence embeddings
                hidden_states = outputs.last_hidden_state
                embeddings = self._pool_embeddings(hidden_states, attention_mask)

                # L2 normalize if requested
                if normalize:
                    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

                # Convert to numpy and store
                batch_embeddings = embeddings.cpu().numpy().astype(np.float32)
                all_embeddings.append(batch_embeddings)

        # Concatenate all batches
        if all_embeddings:
            result = np.vstack(all_embeddings)
        else:
            result = np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        logger.info(f"Encoded {len(texts)} texts into embeddings of shape {result.shape}")
        return result

    def encode_single(
        self,
        text: str,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode a single text into an embedding.

        Args:
            text: Text string to encode
            normalize: Whether to L2-normalize embedding (default: True)

        Returns:
            numpy array of shape (embedding_dim,) with float32 embedding
        """
        embeddings = self.encode_texts([text], batch_size=1, normalize=normalize)
        return embeddings[0]

    def get_zero_embedding(self) -> np.ndarray:
        """
        Get a zero embedding vector.

        Used for missing/empty text.

        Returns:
            numpy array of zeros with shape (embedding_dim,)
        """
        return np.zeros(self.embedding_dim, dtype=np.float32)

    def encode_with_missing(
        self,
        texts: List[str],
        missing_mask: Optional[np.ndarray] = None,
        min_text_length: int = 3,
        batch_size: Optional[int] = None,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode texts with handling for missing/empty text.

        Args:
            texts: List of text strings
            missing_mask: Optional boolean mask (True = missing)
            min_text_length: Texts shorter than this are treated as missing
            batch_size: Batch size for processing
            normalize: Whether to L2-normalize embeddings

        Returns:
            numpy array of shape (N, embedding_dim) with float32 embeddings
            Missing texts get zero vectors
        """
        # Identify missing texts if mask not provided
        if missing_mask is None:
            missing_mask = np.array([
                not t or not t.strip() or len(t.strip()) < min_text_length
                for t in texts
            ])

        # Get valid texts
        valid_indices = np.where(~missing_mask)[0]
        valid_texts = [texts[i] for i in valid_indices]

        # Encode valid texts
        if valid_texts:
            valid_embeddings = self.encode_texts(
                valid_texts,
                batch_size=batch_size,
                normalize=normalize
            )
        else:
            valid_embeddings = np.array([]).reshape(0, self.embedding_dim)

        # Create result with zeros for missing
        result = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)

        # Fill in valid embeddings
        for i, idx in enumerate(valid_indices):
            result[idx] = valid_embeddings[i]

        # Log missing stats
        num_missing = missing_mask.sum()
        if num_missing > 0:
            logger.info(
                f"Encoded {len(texts)} texts: {len(valid_texts)} valid, "
                f"{num_missing} missing (zero vector)"
            )

        return result

    def get_embedding_dim(self) -> int:
        """Get the dimension of embeddings produced by this encoder."""
        return self.embedding_dim
