"""
Visualize matched image pairs side-by-side.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class ImagePairVisualizer:
    """
    Creates side-by-side image pair visualizations with similarity scores.

    Supports:
    - Grid layout of top N pairs
    - PNG/PDF output (static grid)
    """

    def __init__(
        self,
        image_base_dir: Path,
        max_pairs: int = 20,
        thumbnail_size: Tuple[int, int] = (200, 200)
    ):
        self.image_base_dir = Path(image_base_dir)
        self.max_pairs = max_pairs
        self.thumbnail_size = thumbnail_size

    def plot(
        self,
        image_pairs: pd.DataFrame,
        output_path: Path,
        format: str = 'png',
        title: Optional[str] = None
    ) -> Path:
        """
        Generate image pair visualization.

        Args:
            image_pairs: DataFrame with image_id_1, image_id_2, similarity,
                        and image_path_1, image_path_2 (or paths derivable from IDs)
            output_path: Output file path (without extension)
            format: 'png' or 'pdf'
            title: Chart title

        Returns:
            Path to generated file
        """
        output_path = Path(output_path)

        # Get path columns
        path_col_1 = self._find_path_column(image_pairs, '1')
        path_col_2 = self._find_path_column(image_pairs, '2')

        if path_col_1 is None or path_col_2 is None:
            logger.warning("Cannot find image path columns in image_pairs DataFrame")
            return self._create_placeholder(output_path, format)

        # Sort by similarity and take top pairs
        if 'similarity' in image_pairs.columns:
            pairs = image_pairs.nlargest(self.max_pairs, 'similarity')
        else:
            pairs = image_pairs.head(self.max_pairs)

        return self._plot_grid(pairs, path_col_1, path_col_2, output_path, format, title)

    def _find_path_column(self, df: pd.DataFrame, suffix: str) -> Optional[str]:
        """Find the image path column."""
        candidates = [
            f'image_path_{suffix}',
            f'path_{suffix}',
            f'image_{suffix}',
        ]
        for col in candidates:
            if col in df.columns:
                return col
        return None

    def _create_placeholder(self, output_path: Path, format: str) -> Path:
        """Create placeholder when images aren't available."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(
            0.5, 0.5,
            "Image pairs visualization requires image_path columns\n"
            "in the image_pairs.parquet file.",
            ha='center', va='center',
            fontsize=12
        )
        ax.axis('off')

        output_file = output_path.with_suffix(f'.{format}')
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        return output_file

    def _plot_grid(
        self,
        pairs: pd.DataFrame,
        path_col_1: str,
        path_col_2: str,
        output_path: Path,
        format: str,
        title: Optional[str]
    ) -> Path:
        """Generate grid of image pairs."""
        import matplotlib.pyplot as plt
        from PIL import Image

        n_pairs = len(pairs)
        if n_pairs == 0:
            return self._create_placeholder(output_path, format)

        # Create figure with 2 columns per pair
        n_cols = 2
        n_rows = min(n_pairs, self.max_pairs)

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(8, 2.5 * n_rows)
        )

        if n_rows == 1:
            axes = [axes]

        for idx, (_, row) in enumerate(pairs.iterrows()):
            if idx >= n_rows:
                break

            ax_left = axes[idx][0] if n_rows > 1 else axes[0]
            ax_right = axes[idx][1] if n_rows > 1 else axes[1]

            # Load images
            path_1 = self._resolve_path(row[path_col_1])
            path_2 = self._resolve_path(row[path_col_2])

            img_1 = self._load_image(path_1)
            img_2 = self._load_image(path_2)

            # Display images
            if img_1 is not None:
                ax_left.imshow(img_1)
            else:
                ax_left.text(0.5, 0.5, 'Image not found', ha='center', va='center')
                ax_left.set_facecolor('#f0f0f0')

            if img_2 is not None:
                ax_right.imshow(img_2)
            else:
                ax_right.text(0.5, 0.5, 'Image not found', ha='center', va='center')
                ax_right.set_facecolor('#f0f0f0')

            # Remove axes
            ax_left.axis('off')
            ax_right.axis('off')

            # Add similarity score
            similarity = row.get('similarity', 'N/A')
            if isinstance(similarity, float):
                sim_text = f"Similarity: {similarity:.3f}"
            else:
                sim_text = f"Similarity: {similarity}"

            # Add user info if available
            user_1 = row.get('user_id_1', '')
            user_2 = row.get('user_id_2', '')
            if user_1 and user_2:
                sim_text += f"\n{str(user_1)[:10]} vs {str(user_2)[:10]}"

            ax_left.set_title(sim_text, fontsize=10)

        # Overall title
        fig.suptitle(
            title or f"Top {n_rows} Similar Image Pairs",
            fontsize=14,
            fontweight='bold'
        )
        plt.tight_layout()

        output_file = output_path.with_suffix(f'.{format}')
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        logger.info(f"Saved image pairs to {output_file}")
        return output_file

    def _resolve_path(self, path: str) -> Path:
        """Resolve image path relative to base directory."""
        path = Path(path)
        if path.is_absolute() and path.exists():
            return path

        # Try relative to base dir
        full_path = self.image_base_dir / path
        if full_path.exists():
            return full_path

        # Try just the filename
        full_path = self.image_base_dir / path.name
        if full_path.exists():
            return full_path

        return path

    def _load_image(self, path: Path) -> Optional['Image.Image']:
        """Load and resize image."""
        try:
            from PIL import Image

            if not path.exists():
                return None

            img = Image.open(path)
            img = img.convert('RGB')

            # Resize maintaining aspect ratio
            img.thumbnail(self.thumbnail_size, Image.Resampling.LANCZOS)

            return img

        except Exception as e:
            logger.debug(f"Failed to load image {path}: {e}")
            return None
