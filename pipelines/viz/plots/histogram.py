"""
Visualize similarity score and match count distributions.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class HistogramVisualizer:
    """
    Creates histograms of similarity score and match count distributions.

    Supports:
    - Single experiment histogram
    - Interactive (Plotly) and static (matplotlib) output
    """

    def __init__(
        self,
        bins: int = 50,
        similarity_column: str = 'avg_similarity',
        count_column: str = 'match_count'
    ):
        self.bins = bins
        self.similarity_column = similarity_column
        self.count_column = count_column

    def plot(
        self,
        user_pairs: pd.DataFrame,
        output_path: Path,
        format: str = 'html',
        title: Optional[str] = None
    ) -> Path:
        """
        Generate distribution histograms.

        Args:
            user_pairs: DataFrame with avg_similarity and/or match_count columns
            output_path: Output file path (without extension)
            format: 'html', 'png', or 'pdf'
            title: Chart title (auto-generated if None)

        Returns:
            Path to generated file
        """
        output_path = Path(output_path)

        if format == 'html':
            return self._plot_plotly(user_pairs, output_path, title)
        else:
            return self._plot_matplotlib(user_pairs, output_path, format, title)

    def _plot_plotly(
        self,
        user_pairs: pd.DataFrame,
        output_path: Path,
        title: Optional[str]
    ) -> Path:
        """Generate interactive Plotly histograms."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        has_similarity = self.similarity_column in user_pairs.columns
        has_count = self.count_column in user_pairs.columns

        n_plots = sum([has_similarity, has_count])
        if n_plots == 0:
            raise ValueError("No similarity or count columns found in data")

        fig = make_subplots(
            rows=1, cols=n_plots,
            subplot_titles=[
                'Similarity Distribution' if has_similarity else None,
                'Match Count Distribution' if has_count else None
            ]
        )

        col = 1

        if has_similarity:
            similarities = user_pairs[self.similarity_column].dropna()
            fig.add_trace(
                go.Histogram(
                    x=similarities,
                    nbinsx=self.bins,
                    name='Similarity',
                    marker_color='#1f77b4',
                    hovertemplate='Similarity: %{x:.3f}<br>Count: %{y}<extra></extra>'
                ),
                row=1, col=col
            )

            # Add mean/median lines
            mean_val = similarities.mean()
            median_val = similarities.median()

            fig.add_vline(
                x=mean_val, line_dash="dash", line_color="red",
                annotation_text=f"Mean: {mean_val:.3f}",
                row=1, col=col
            )
            fig.add_vline(
                x=median_val, line_dash="dash", line_color="green",
                annotation_text=f"Median: {median_val:.3f}",
                row=1, col=col
            )

            col += 1

        if has_count:
            counts = user_pairs[self.count_column].dropna()
            fig.add_trace(
                go.Histogram(
                    x=counts,
                    nbinsx=min(self.bins, int(counts.max()) + 1),
                    name='Match Count',
                    marker_color='#ff7f0e',
                    hovertemplate='Matches: %{x}<br>Count: %{y}<extra></extra>'
                ),
                row=1, col=col
            )

            mean_val = counts.mean()
            fig.add_vline(
                x=mean_val, line_dash="dash", line_color="red",
                annotation_text=f"Mean: {mean_val:.1f}",
                row=1, col=col
            )

        fig.update_layout(
            title=title or f"Distribution Analysis ({len(user_pairs):,} user pairs)",
            showlegend=False,
            height=400,
            template='plotly_white'
        )

        if has_similarity:
            fig.update_xaxes(title_text="Similarity Score", row=1, col=1)
            fig.update_yaxes(title_text="Count", row=1, col=1)

        if has_count:
            fig.update_xaxes(title_text="Match Count", row=1, col=n_plots)
            fig.update_yaxes(title_text="Count", row=1, col=n_plots)

        output_file = output_path.with_suffix('.html')
        fig.write_html(str(output_file), include_plotlyjs='cdn')
        logger.info(f"Saved interactive histogram to {output_file}")

        return output_file

    def _plot_matplotlib(
        self,
        user_pairs: pd.DataFrame,
        output_path: Path,
        format: str,
        title: Optional[str]
    ) -> Path:
        """Generate static matplotlib histograms."""
        import matplotlib.pyplot as plt

        has_similarity = self.similarity_column in user_pairs.columns
        has_count = self.count_column in user_pairs.columns

        n_plots = sum([has_similarity, has_count])
        if n_plots == 0:
            raise ValueError("No similarity or count columns found in data")

        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
        if n_plots == 1:
            axes = [axes]

        ax_idx = 0

        if has_similarity:
            ax = axes[ax_idx]
            similarities = user_pairs[self.similarity_column].dropna()

            ax.hist(similarities, bins=self.bins, edgecolor='black', alpha=0.7, color='#1f77b4')

            mean_val = similarities.mean()
            median_val = similarities.median()

            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {mean_val:.3f}')
            ax.axvline(median_val, color='green', linestyle='--', linewidth=2,
                       label=f'Median: {median_val:.3f}')

            ax.set_xlabel('Similarity Score', fontsize=12)
            ax.set_ylabel('Count', fontsize=12)
            ax.set_title('Similarity Distribution', fontsize=14)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)

            ax_idx += 1

        if has_count:
            ax = axes[ax_idx]
            counts = user_pairs[self.count_column].dropna()

            ax.hist(counts, bins=min(self.bins, int(counts.max()) + 1),
                    edgecolor='black', alpha=0.7, color='#ff7f0e')

            mean_val = counts.mean()
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {mean_val:.1f}')

            ax.set_xlabel('Match Count', fontsize=12)
            ax.set_ylabel('Count', fontsize=12)
            ax.set_title('Match Count Distribution', fontsize=14)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)

        fig.suptitle(
            title or f"Distribution Analysis ({len(user_pairs):,} user pairs)",
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()

        output_file = output_path.with_suffix(f'.{format}')
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        logger.info(f"Saved histogram to {output_file}")
        return output_file
