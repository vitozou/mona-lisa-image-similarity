"""
PCA Dimensionality Reducer

Optional PCA reduction for fused embeddings to reduce dimensionality
while preserving variance.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Union
import logging

logger = logging.getLogger(__name__)


class PCAReducer:
    """
    Optional PCA dimensionality reduction for fused embeddings.

    Reduces concatenated embeddings (e.g., 1536-dim) to a smaller
    dimension (e.g., 768-dim) while preserving most variance.
    """

    def __init__(
        self,
        input_dim: int = 1536,
        output_dim: int = 768,
        whiten: bool = False,
        random_state: int = 42
    ):
        """
        Initialize PCA reducer.

        Args:
            input_dim: Expected input dimension
            output_dim: Target output dimension
            whiten: Whether to apply whitening (decorrelation + unit variance)
            random_state: Random seed for reproducibility
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.whiten = whiten
        self.random_state = random_state
        self.fitted = False

        try:
            from sklearn.decomposition import PCA
            self.pca = PCA(
                n_components=output_dim,
                whiten=whiten,
                random_state=random_state
            )
        except ImportError:
            raise ImportError(
                "scikit-learn not installed. "
                "Install with: pip install scikit-learn"
            )

    def _l2_normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """L2-normalize embeddings along last axis."""
        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return embeddings / norms

    def fit(self, embeddings: np.ndarray) -> 'PCAReducer':
        """
        Fit PCA on training embeddings.

        Args:
            embeddings: Training embeddings, shape (N, input_dim)

        Returns:
            Self for chaining
        """
        if embeddings.shape[1] != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, "
                f"got {embeddings.shape[1]}"
            )

        logger.info(f"Fitting PCA: {self.input_dim} -> {self.output_dim}")
        self.pca.fit(embeddings)
        self.fitted = True

        # Log variance explained
        explained_var = sum(self.pca.explained_variance_ratio_)
        logger.info(f"PCA fitted. Explained variance: {explained_var:.4f}")

        return self

    def transform(
        self,
        embeddings: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Transform embeddings using fitted PCA.

        Args:
            embeddings: Input embeddings, shape (N, input_dim)
            normalize: Whether to L2-normalize after transformation

        Returns:
            Reduced embeddings, shape (N, output_dim)
        """
        if not self.fitted:
            raise ValueError("PCA not fitted. Call fit() first.")

        if embeddings.shape[1] != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, "
                f"got {embeddings.shape[1]}"
            )

        # Transform
        reduced = self.pca.transform(embeddings)

        # Re-normalize after PCA
        if normalize:
            reduced = self._l2_normalize(reduced)

        return reduced.astype(np.float32)

    def fit_transform(
        self,
        embeddings: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Fit and transform in one step.

        Args:
            embeddings: Input embeddings, shape (N, input_dim)
            normalize: Whether to L2-normalize after transformation

        Returns:
            Reduced embeddings, shape (N, output_dim)
        """
        self.fit(embeddings)
        return self.transform(embeddings, normalize=normalize)

    def save(self, path: Union[str, Path]) -> None:
        """
        Save fitted PCA model.

        Args:
            path: Path to save model
        """
        if not self.fitted:
            raise ValueError("Cannot save unfitted PCA model")

        try:
            import joblib
        except ImportError:
            raise ImportError(
                "joblib not installed. "
                "Install with: pip install joblib"
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_data = {
            'pca': self.pca,
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'whiten': self.whiten
        }

        joblib.dump(save_data, path)
        logger.info(f"Saved PCA model to {path}")

    def load(self, path: Union[str, Path]) -> 'PCAReducer':
        """
        Load fitted PCA model.

        Args:
            path: Path to load model from

        Returns:
            Self for chaining
        """
        try:
            import joblib
        except ImportError:
            raise ImportError(
                "joblib not installed. "
                "Install with: pip install joblib"
            )

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PCA model not found: {path}")

        save_data = joblib.load(path)

        self.pca = save_data['pca']
        self.input_dim = save_data['input_dim']
        self.output_dim = save_data['output_dim']
        self.whiten = save_data['whiten']
        self.fitted = True

        logger.info(f"Loaded PCA model from {path}")
        return self

    def get_output_dim(self) -> int:
        """Get the output dimension."""
        return self.output_dim

    def get_explained_variance_ratio(self) -> Optional[np.ndarray]:
        """Get explained variance ratio per component."""
        if not self.fitted:
            return None
        return self.pca.explained_variance_ratio_

    def get_total_explained_variance(self) -> Optional[float]:
        """Get total explained variance."""
        if not self.fitted:
            return None
        return sum(self.pca.explained_variance_ratio_)
