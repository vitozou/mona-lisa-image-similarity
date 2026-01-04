"""
Visualization configuration.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class VizConfig:
    """Configuration for visualization generation."""

    # Output formats
    formats: List[str] = field(default_factory=lambda: ['html', 'png'])

    # Image pairs
    max_image_pairs: int = 20
    thumbnail_size: Tuple[int, int] = (200, 200)

    # Network graph
    max_graph_nodes: int = 500
    max_graph_edges: int = 2000
    graph_layout: str = 'spring'  # 'spring', 'kamada_kawai', 'circular'

    # Histogram
    histogram_bins: int = 50

    # Embedding space
    embedding_method: str = 'tsne'  # 'umap' or 'tsne'
    max_embedding_points: int = 5000

    # Figure settings
    dpi: int = 150
    figsize_default: Tuple[int, int] = (10, 8)

    # Color palette (colorblind-friendly)
    color_palette: List[str] = field(default_factory=lambda: [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
    ])
