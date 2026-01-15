"""
Main visualization generator that orchestrates all visualization types.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import VizConfig
from .utils import ensure_output_dir

logger = logging.getLogger(__name__)


class VizGenerator:
    """
    Generates visualizations for pipeline outputs.

    Auto-detects available data and generates appropriate visualizations.
    Supports both interactive HTML and static PNG/PDF outputs.
    """

    def __init__(
        self,
        output_dir: Path,
        config: Optional[VizConfig] = None,
        image_base_dir: Optional[Path] = None
    ):
        """
        Initialize visualization generator.

        Args:
            output_dir: Pipeline output directory (e.g., output/experiments/exact_hash/)
            config: Visualization configuration (uses defaults if None)
            image_base_dir: Base directory for source images (for image pair viz)
        """
        self.output_dir = Path(output_dir)
        self.config = config or VizConfig()
        self.image_base_dir = Path(image_base_dir) if image_base_dir else None

        # Create viz output directory
        self.viz_dir = ensure_output_dir(self.output_dir / 'viz')

    def generate_all(self) -> Dict[str, List[Path]]:
        """
        Generate all applicable visualizations.

        Returns:
            Dict mapping visualization name to list of output paths
        """
        outputs = {}

        logger.info(f"Generating visualizations in {self.viz_dir}")

        # 1. Load user pairs (required for most visualizations)
        user_pairs = self._load_user_pairs()

        if user_pairs is not None and len(user_pairs) > 0:
            # Histogram of similarity/match counts
            try:
                paths = self._generate_histogram(user_pairs)
                if paths:
                    outputs['histogram'] = paths
            except Exception as e:
                logger.warning(f"Failed to generate histogram: {e}")

            # Network graph
            try:
                paths = self._generate_network_graph(user_pairs)
                if paths:
                    outputs['network_graph'] = paths
            except Exception as e:
                logger.warning(f"Failed to generate network graph: {e}")
        else:
            logger.info("No user pairs found, skipping user-pair visualizations")

        # 2. Image pair samples (requires image_pairs + images)
        image_pairs = self._load_image_pairs()
        if image_pairs is not None and len(image_pairs) > 0:
            try:
                paths = self._generate_image_pairs(image_pairs)
                if paths:
                    outputs['image_pairs'] = paths
            except Exception as e:
                logger.warning(f"Failed to generate image pairs viz: {e}")

        # 3. Embedding space (requires embeddings)
        embeddings, metadata = self._load_embeddings()
        if embeddings is not None:
            try:
                cluster_labels = self._load_cluster_labels()
                paths = self._generate_embedding_space(embeddings, metadata, cluster_labels)
                if paths:
                    outputs['embedding_space'] = paths
            except Exception as e:
                logger.warning(f"Failed to generate embedding space viz: {e}")

        # 4. Cluster network (requires super embeddings)
        super_emb_data = self._load_super_embeddings()
        if super_emb_data is not None:
            centroid_meta, cluster_edges, emb_metadata = super_emb_data
            try:
                paths = self._generate_cluster_network(centroid_meta, cluster_edges, emb_metadata)
                if paths:
                    outputs['cluster_network'] = paths
            except Exception as e:
                logger.warning(f"Failed to generate cluster network viz: {e}")

        # Summary
        total_files = sum(len(paths) for paths in outputs.values())
        logger.info(f"Generated {total_files} visualization files")
        for name, paths in outputs.items():
            for path in paths:
                logger.info(f"  {name}: {path.name}")

        return outputs

    def _load_user_pairs(self) -> Optional[pd.DataFrame]:
        """Load user_pairs.parquet from output directory."""
        paths = [
            self.output_dir / 'user_pairs.parquet',
            self.output_dir / 'matching' / 'user_pairs.parquet',
            self.output_dir / 'coordination' / 'user_pairs.parquet',
            self.output_dir / 'coordinated_pairs.parquet',  # IMAGE-CENTRIC_CLUSTERING output
            self.output_dir / 'matching' / 'user_edges.parquet',  # PERCEPTUAL_HASH output
            self.output_dir / 'similarity_search' / 'user_edges.parquet',  # CO-IMAGE output
            self.output_dir / 'clusters' / 'cluster_edges.parquet',  # CO-IMAGE cluster output
        ]
        for path in paths:
            if path.exists():
                df = pd.read_parquet(path)
                logger.info(f"Loaded {len(df)} user pairs from {path.name}")
                return df
        return None

    def _load_image_pairs(self) -> Optional[pd.DataFrame]:
        """Load image_pairs.parquet from similarity directory."""
        paths = [
            self.output_dir / 'similarity' / 'image_pairs.parquet',
            self.output_dir / 'matching' / 'image_pairs.parquet',
            self.output_dir / 'image_pairs.parquet',
        ]
        for path in paths:
            if path.exists():
                df = pd.read_parquet(path)
                logger.info(f"Loaded {len(df)} image pairs from {path.name}")
                return df
        return None

    def _load_embeddings(self):
        """Load embeddings and metadata if available."""
        # Check common embedding locations
        for encoder in ['clip', 'dinov2']:
            emb_dir = self.output_dir / 'embeddings' / encoder
            if not emb_dir.exists():
                continue

            # Look for embedding files
            npy_files = list(emb_dir.glob('embeddings_*.npy'))
            meta_files = list(emb_dir.glob('metadata_*.parquet'))

            if npy_files and meta_files:
                try:
                    # Load all shards
                    embeddings_list = []
                    metadata_list = []

                    for npy_file in sorted(npy_files):
                        embeddings_list.append(np.load(npy_file))

                    for meta_file in sorted(meta_files):
                        metadata_list.append(pd.read_parquet(meta_file))

                    embeddings = np.vstack(embeddings_list)
                    metadata = pd.concat(metadata_list, ignore_index=True)

                    logger.info(f"Loaded {len(embeddings)} embeddings from {encoder}")
                    return embeddings, metadata
                except Exception as e:
                    logger.warning(f"Failed to load embeddings from {emb_dir}: {e}")

        return None, None

    def _load_cluster_labels(self) -> Optional[np.ndarray]:
        """Load cluster labels if available."""
        paths = [
            self.output_dir / 'clusters' / 'image_clusters.parquet',
            self.output_dir / 'clustering' / 'cluster_assignments.parquet',
        ]
        for path in paths:
            if path.exists():
                df = pd.read_parquet(path)
                if 'cluster_id' in df.columns:
                    return df['cluster_id'].values
        return None

    def _generate_histogram(self, user_pairs: pd.DataFrame) -> List[Path]:
        """Generate similarity/match count histogram."""
        from .plots import HistogramVisualizer

        viz = HistogramVisualizer(bins=self.config.histogram_bins)
        output_path = self.viz_dir / 'histogram'

        paths = []
        for fmt in self.config.formats:
            try:
                path = viz.plot(user_pairs, output_path, format=fmt)
                paths.append(path)
            except Exception as e:
                logger.warning(f"Failed to generate histogram in {fmt} format: {e}")

        return paths

    def _generate_network_graph(self, user_pairs: pd.DataFrame) -> List[Path]:
        """Generate user coordination network graph."""
        from .plots import NetworkGraphVisualizer

        viz = NetworkGraphVisualizer(
            max_nodes=self.config.max_graph_nodes,
            max_edges=self.config.max_graph_edges,
            layout=self.config.graph_layout
        )
        output_path = self.viz_dir / 'network_graph'

        paths = []
        for fmt in self.config.formats:
            try:
                path = viz.plot(user_pairs, output_path, format=fmt)
                paths.append(path)
            except Exception as e:
                logger.warning(f"Failed to generate network graph in {fmt} format: {e}")

        return paths

    def _generate_image_pairs(self, image_pairs: pd.DataFrame) -> List[Path]:
        """Generate image pair samples visualization."""
        from .plots import ImagePairVisualizer

        # Need image_base_dir to load actual images
        if self.image_base_dir is None:
            logger.info("Skipping image pairs viz (no image_base_dir specified)")
            return []

        viz = ImagePairVisualizer(
            image_base_dir=self.image_base_dir,
            max_pairs=self.config.max_image_pairs,
            thumbnail_size=self.config.thumbnail_size
        )
        output_path = self.viz_dir / 'image_pairs'

        paths = []
        # Only generate static format for image pairs (HTML with embedded images is large)
        for fmt in ['png']:
            if fmt in self.config.formats or 'png' in self.config.formats:
                try:
                    path = viz.plot(image_pairs, output_path, format=fmt)
                    paths.append(path)
                except Exception as e:
                    logger.warning(f"Failed to generate image pairs viz: {e}")

        return paths

    def _generate_embedding_space(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        cluster_labels: Optional[np.ndarray]
    ) -> List[Path]:
        """Generate embedding space visualization."""
        from .plots import EmbeddingSpaceVisualizer

        viz = EmbeddingSpaceVisualizer(
            method=self.config.embedding_method,
            max_points=self.config.max_embedding_points
        )
        output_path = self.viz_dir / 'embedding_space'

        paths = []
        for fmt in self.config.formats:
            try:
                path = viz.plot(
                    embeddings=embeddings,
                    metadata=metadata,
                    cluster_labels=cluster_labels,
                    output_path=output_path,
                    format=fmt
                )
                paths.append(path)
            except Exception as e:
                logger.warning(f"Failed to generate embedding space in {fmt} format: {e}")

        return paths

    def _load_super_embeddings(self):
        """Load super embedding outputs if available."""
        # Check for super embeddings directory
        super_emb_dirs = [
            self.output_dir / 'super_embeddings',
        ]

        for super_emb_dir in super_emb_dirs:
            if not super_emb_dir.exists():
                continue

            centroid_meta_path = super_emb_dir / 'centroid_metadata.parquet'
            cluster_edges_path = super_emb_dir / 'cluster_edges.parquet'

            if not centroid_meta_path.exists() or not cluster_edges_path.exists():
                continue

            try:
                centroid_meta = pd.read_parquet(centroid_meta_path)
                cluster_edges = pd.read_parquet(cluster_edges_path)

                # Load embeddings metadata
                _, emb_metadata = self._load_embeddings()

                if emb_metadata is None:
                    logger.warning("No embeddings metadata found for cluster network viz")
                    return None

                logger.info(f"Loaded super embeddings: {len(centroid_meta)} clusters, "
                            f"{len(cluster_edges)} edges")
                return centroid_meta, cluster_edges, emb_metadata

            except Exception as e:
                logger.warning(f"Failed to load super embeddings: {e}")

        return None

    def _generate_cluster_network(
        self,
        centroid_metadata: pd.DataFrame,
        cluster_edges: pd.DataFrame,
        embeddings_metadata: pd.DataFrame
    ) -> List[Path]:
        """Generate cluster similarity network visualization."""
        from .plots import ClusterNetworkVisualizer

        if self.image_base_dir is None:
            logger.info("Skipping cluster network viz (no image_base_dir specified)")
            return []

        viz = ClusterNetworkVisualizer(
            max_nodes=100,
            max_edges=200,
            images_per_node=3
        )
        output_path = self.viz_dir / 'cluster_network'

        paths = []
        for fmt in self.config.formats:
            try:
                path = viz.plot(
                    centroid_metadata=centroid_metadata,
                    cluster_edges=cluster_edges,
                    embeddings_metadata=embeddings_metadata,
                    image_base_dir=self.image_base_dir,
                    output_path=output_path,
                    format=fmt
                )
                paths.append(path)
            except Exception as e:
                logger.warning(f"Failed to generate cluster network in {fmt} format: {e}")

        return paths
