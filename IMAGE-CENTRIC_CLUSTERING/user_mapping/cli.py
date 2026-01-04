"""
CLI for IMAGE-CENTRIC_CLUSTERING Pipeline - Layer 3: User Mapping

Maps users to their image clusters by joining cluster assignments
with user metadata.

Usage:
    python -m IMAGE-CENTRIC_CLUSTERING.user_mapping.cli \
        --clusters output/clusters/image_clusters.parquet \
        --metadata output/embeddings/clip/
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from .mapper import UserClusterMapper, load_metadata

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Map users to image clusters for IMAGE-CENTRIC_CLUSTERING pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python -m IMAGE-CENTRIC_CLUSTERING.user_mapping.cli \\
        --clusters output/clusters/image_clusters.parquet \\
        --metadata output/embeddings/clip/

    # With minimum images filter
    python -m IMAGE-CENTRIC_CLUSTERING.user_mapping.cli \\
        --clusters output/clusters/image_clusters.parquet \\
        --metadata output/embeddings/clip/ \\
        --min-images 2
        """
    )

    parser.add_argument(
        '--clusters', '-c',
        type=str,
        required=True,
        help='Path to image_clusters.parquet from Layer 2'
    )

    parser.add_argument(
        '--metadata', '-m',
        type=str,
        required=True,
        help='Path to metadata directory or file from Layer 1'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/user_mapping',
        help='Output directory (default: output/user_mapping)'
    )

    parser.add_argument(
        '--min-images',
        type=int,
        default=1,
        help='Minimum images per cluster to count user-cluster relationship (default: 1)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input paths
    clusters_path = Path(args.clusters)
    if not clusters_path.exists():
        logger.error(f"Clusters file not found: {args.clusters}")
        return 1

    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        logger.error(f"Metadata path not found: {args.metadata}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load image clusters
    logger.info(f"Loading image clusters from {args.clusters}")
    clusters_df = pd.read_parquet(clusters_path)
    logger.info(f"Loaded {len(clusters_df)} image cluster assignments")

    # Load metadata
    logger.info(f"Loading metadata from {args.metadata}")
    try:
        metadata_df = load_metadata(metadata_path)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1
    logger.info(f"Loaded {len(metadata_df)} metadata records")

    # Initialize mapper
    mapper = UserClusterMapper(min_images_per_cluster=args.min_images)
    logger.info(f"Using: {mapper}")

    # Build user-cluster matrix
    logger.info("Building user-cluster matrix...")
    matrix_df = mapper.build_user_cluster_matrix(clusters_df, metadata_df)

    if len(matrix_df) == 0:
        logger.warning("No user-cluster pairs found!")
        return 0

    # Get and print statistics
    stats = mapper.get_stats()
    logger.info("=" * 50)
    logger.info("User-Cluster Mapping Statistics:")
    logger.info(f"  Total users: {stats['total_users']}")
    logger.info(f"  Total clusters: {stats['total_clusters']}")
    logger.info(f"  Total user-cluster pairs: {stats['total_pairs']}")
    logger.info(f"  Total images mapped: {stats['total_images']}")
    logger.info(f"  Avg clusters per user: {stats['avg_clusters_per_user']:.2f}")
    logger.info(f"  Max clusters per user: {stats['max_clusters_per_user']}")
    logger.info(f"  Avg users per cluster: {stats['avg_users_per_cluster']:.2f}")
    logger.info(f"  Max users per cluster: {stats['max_users_per_cluster']}")
    logger.info(f"  Avg images per pair: {stats['avg_images_per_pair']:.2f}")
    logger.info("=" * 50)

    # Save user-cluster matrix
    output_path = output_dir / 'user_cluster_matrix.parquet'
    matrix_df.to_parquet(output_path, index=False)
    logger.info(f"Saved user-cluster matrix to {output_path}")

    # Also save as CSV for easy viewing
    csv_path = output_dir / 'user_cluster_matrix.csv'
    matrix_df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Save statistics
    stats_df = pd.DataFrame([stats])
    stats_path = output_dir / 'mapping_stats.parquet'
    stats_df.to_parquet(stats_path, index=False)
    logger.info(f"Saved statistics to {stats_path}")

    # Optionally save user_clusters dict as JSON for Layer 4
    user_clusters = mapper.get_user_clusters(matrix_df)
    user_clusters_serializable = {k: list(v) for k, v in user_clusters.items()}

    import json
    json_path = output_dir / 'user_clusters.json'
    with open(json_path, 'w') as f:
        json.dump(user_clusters_serializable, f)
    logger.info(f"Saved user clusters lookup to {json_path}")

    logger.info("Layer 3 (User Mapping) complete!")
    logger.info(f"Output saved to {output_dir}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
