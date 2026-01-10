"""
Visualize image embedding space using dimensionality reduction.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EmbeddingSpaceVisualizer:
    """
    Creates 2D projections of embedding space using t-SNE or UMAP.

    Points colored by:
    - Cluster ID (if available)
    - User ID (for small datasets)
    """

    def __init__(
        self,
        method: str = 'tsne',  # 'umap' or 'tsne'
        max_points: int = 5000,
        perplexity: int = 30,  # For t-SNE
        n_neighbors: int = 15,  # For UMAP
        random_state: int = 42
    ):
        self.method = method
        self.max_points = max_points
        self.perplexity = perplexity
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def plot(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        cluster_labels: Optional[np.ndarray] = None,
        output_path: Path = None,
        format: str = 'html',
        title: Optional[str] = None
    ) -> Path:
        """
        Generate embedding space visualization.

        Args:
            embeddings: (N, dim) array of embeddings
            metadata: DataFrame with image metadata
            cluster_labels: Optional (N,) array of cluster IDs
            output_path: Output file path
            format: 'html', 'png', or 'pdf'
            title: Chart title

        Returns:
            Path to generated file
        """
        output_path = Path(output_path)

        # Subsample if too large
        n_samples = len(embeddings)
        indices = np.arange(n_samples)

        if n_samples > self.max_points:
            np.random.seed(self.random_state)
            indices = np.random.choice(n_samples, self.max_points, replace=False)
            indices.sort()

            embeddings = embeddings[indices]
            metadata = metadata.iloc[indices].reset_index(drop=True)
            if cluster_labels is not None:
                cluster_labels = cluster_labels[indices]

            logger.info(f"Subsampled to {self.max_points} points for visualization")

        # Compute 2D projection
        logger.info(f"Computing {self.method.upper()} projection for {len(embeddings)} points...")
        coords_2d = self._reduce_dimensions(embeddings)

        # Prepare plotting data
        plot_df = metadata.copy()
        plot_df['x'] = coords_2d[:, 0]
        plot_df['y'] = coords_2d[:, 1]

        if cluster_labels is not None:
            plot_df['cluster'] = cluster_labels
            color_col = 'cluster'
        elif 'user_id' in plot_df.columns and plot_df['user_id'].nunique() <= 50:
            color_col = 'user_id'
        else:
            color_col = None

        if format == 'html':
            return self._plot_plotly(plot_df, color_col, output_path, title)
        else:
            return self._plot_matplotlib(plot_df, color_col, output_path, format, title)

    def _reduce_dimensions(self, embeddings: np.ndarray) -> np.ndarray:
        """Reduce embeddings to 2D using t-SNE or UMAP."""
        method = self.method

        # Try UMAP first if requested
        if method == 'umap':
            try:
                import umap
                logger.info("Using UMAP for dimensionality reduction")
                reducer = umap.UMAP(
                    n_neighbors=self.n_neighbors,
                    random_state=self.random_state,
                    n_components=2,
                    min_dist=0.1
                )
                return reducer.fit_transform(embeddings)
            except ImportError:
                logger.warning("UMAP not available, falling back to t-SNE")
                method = 'tsne'

        # t-SNE fallback
        from sklearn.manifold import TSNE

        logger.info("Using t-SNE for dimensionality reduction")
        perplexity = min(self.perplexity, len(embeddings) - 1)
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=self.random_state,
            max_iter=1000,
            init='pca'
        )
        return reducer.fit_transform(embeddings)

    def _plot_plotly(
        self,
        plot_df: pd.DataFrame,
        color_col: Optional[str],
        output_path: Path,
        title: Optional[str]
    ) -> Path:
        """Generate interactive Plotly scatter plot."""
        import plotly.express as px

        hover_data = []
        if 'user_id' in plot_df.columns:
            hover_data.append('user_id')
        if 'image_path' in plot_df.columns:
            plot_df['image_name'] = plot_df['image_path'].apply(
                lambda x: Path(x).name if pd.notna(x) else 'N/A'
            )
            hover_data.append('image_name')

        fig = px.scatter(
            plot_df,
            x='x', y='y',
            color=color_col,
            hover_data=hover_data if hover_data else None,
            title=title or f"Image Embedding Space ({len(plot_df):,} images)",
            opacity=0.6
        )

        fig.update_traces(marker=dict(size=5))

        fig.update_layout(
            xaxis_title=f"{self.method.upper()} Dimension 1",
            yaxis_title=f"{self.method.upper()} Dimension 2",
            template='plotly_white',
            height=700
        )

        # If too many categories, hide legend
        if color_col and plot_df[color_col].nunique() > 20:
            fig.update_layout(showlegend=False)

        output_file = output_path.with_suffix('.html')
        fig.write_html(str(output_file), include_plotlyjs='cdn')

        logger.info(f"Saved interactive embedding plot to {output_file}")
        return output_file

    def _plot_matplotlib(
        self,
        plot_df: pd.DataFrame,
        color_col: Optional[str],
        output_path: Path,
        format: str,
        title: Optional[str]
    ) -> Path:
        """Generate static matplotlib scatter plot."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 10))

        if color_col and color_col in plot_df.columns:
            unique_vals = plot_df[color_col].nunique()

            if unique_vals <= 20:
                # Categorical coloring with legend
                for i, val in enumerate(plot_df[color_col].unique()):
                    mask = plot_df[color_col] == val
                    ax.scatter(
                        plot_df.loc[mask, 'x'],
                        plot_df.loc[mask, 'y'],
                        label=str(val)[:15],
                        alpha=0.6,
                        s=15
                    )
                ax.legend(
                    bbox_to_anchor=(1.02, 1),
                    loc='upper left',
                    fontsize=8,
                    title=color_col
                )
            else:
                # Continuous/many categories - use colormap
                if plot_df[color_col].dtype in ['int64', 'float64']:
                    scatter = ax.scatter(
                        plot_df['x'],
                        plot_df['y'],
                        c=plot_df[color_col],
                        alpha=0.6,
                        s=15,
                        cmap='viridis'
                    )
                    plt.colorbar(scatter, ax=ax, label=color_col)
                else:
                    # Categorical but too many - just use single color
                    ax.scatter(plot_df['x'], plot_df['y'], alpha=0.6, s=15, c='#1f77b4')
        else:
            ax.scatter(plot_df['x'], plot_df['y'], alpha=0.6, s=15, c='#1f77b4')

        ax.set_xlabel(f'{self.method.upper()} Dimension 1', fontsize=12)
        ax.set_ylabel(f'{self.method.upper()} Dimension 2', fontsize=12)
        ax.set_title(
            title or f"Image Embedding Space ({len(plot_df):,} images)",
            fontsize=14,
            fontweight='bold'
        )

        # Add stats
        stats_text = f"Points: {len(plot_df):,}"
        if color_col and color_col in plot_df.columns:
            stats_text += f"\n{color_col}s: {plot_df[color_col].nunique()}"

        ax.text(
            0.02, 0.02, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

        output_file = output_path.with_suffix(f'.{format}')
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        logger.info(f"Saved embedding plot to {output_file}")
        return output_file
