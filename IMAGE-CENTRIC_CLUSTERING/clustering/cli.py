"""
CLI for IMAGE-CENTRIC_CLUSTERING Pipeline - Layer 2: Image Clustering

Clusters image embeddings using K-Means, HDBSCAN, or DBSCAN algorithms.

Usage:
    python -m IMAGE-CENTRIC_CLUSTERING.clustering.cli --embeddings-dir output/embeddings/clip/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .clusterer import ImageClusterer, CLUSTERERS
from .utils import load_embeddings, print_cluster_stats, get_cluster_distribution

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Cluster image embeddings for IMAGE-CENTRIC_CLUSTERING pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # K-Means with 100 clusters (default)
    python -m IMAGE-CENTRIC_CLUSTERING.clustering.cli \\
        --embeddings-dir output/embeddings/clip/

    # K-Means with 200 clusters
    python -m IMAGE-CENTRIC_CLUSTERING.clustering.cli \\
        --embeddings-dir output/embeddings/clip/ \\
        --algorithm kmeans --n-clusters 200

    # HDBSCAN with min_cluster_size=10
    python -m IMAGE-CENTRIC_CLUSTERING.clustering.cli \\
        --embeddings-dir output/embeddings/clip/ \\
        --algorithm hdbscan --min-cluster-size 10

    # DBSCAN with eps=0.3
    python -m IMAGE-CENTRIC_CLUSTERING.clustering.cli \\
        --embeddings-dir output/embeddings/clip/ \\
        --algorithm dbscan --eps 0.3
        """
    )

    parser.add_argument(
        '--embeddings-dir', '-i',
        type=str,
        required=True,
        help='Path to Layer 1 output (directory with embeddings_*.npy and metadata_*.parquet)'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/clusters',
        help='Output directory for clustering results (default: output/clusters)'
    )

    parser.add_argument(
        '--algorithm', '-a',
        type=str,
        choices=list(CLUSTERERS.keys()),
        default='kmeans',
        help='Clustering algorithm: kmeans, hdbscan, dbscan (default: kmeans)'
    )

    # K-Means parameters
    parser.add_argument(
        '--n-clusters', '-k',
        type=int,
        default=100,
        help='Number of clusters for K-Means (default: 100)'
    )

    # HDBSCAN parameters
    parser.add_argument(
        '--min-cluster-size',
        type=int,
        default=5,
        help='Minimum cluster size for HDBSCAN (default: 5)'
    )

    # DBSCAN parameters
    parser.add_argument(
        '--eps',
        type=float,
        default=0.5,
        help='Epsilon (neighborhood distance) for DBSCAN (default: 0.5)'
    )

    parser.add_argument(
        '--min-samples',
        type=int,
        default=3,
        help='Minimum samples for core points in DBSCAN/HDBSCAN (default: 3)'
    )

    # Common parameters
    parser.add_argument(
        '--metric',
        type=str,
        choices=['euclidean', 'cosine'],
        default='euclidean',
        help='Distance metric for HDBSCAN/DBSCAN (default: euclidean)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input directory
    embeddings_dir = Path(args.embeddings_dir)
    if not embeddings_dir.exists():
        logger.error(f"Embeddings directory not found: {args.embeddings_dir}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load embeddings
    logger.info(f"Loading embeddings from {args.embeddings_dir}")
    try:
        embeddings, metadata = load_embeddings(embeddings_dir)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to load embeddings: {e}")
        return 1

    logger.info(f"Loaded {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")

    # Build algorithm-specific kwargs
    kwargs = {}
    if args.algorithm == 'kmeans':
        kwargs = {
            'n_clusters': args.n_clusters,
            'random_state': 42,
        }
    elif args.algorithm == 'hdbscan':
        kwargs = {
            'min_cluster_size': args.min_cluster_size,
            'min_samples': args.min_samples,
            'metric': args.metric,
        }
    elif args.algorithm == 'dbscan':
        kwargs = {
            'eps': args.eps,
            'min_samples': args.min_samples,
            'metric': args.metric,
        }

    # Initialize clusterer
    logger.info(f"Initializing {args.algorithm.upper()} clusterer")
    try:
        clusterer = ImageClusterer(algorithm=args.algorithm, **kwargs)
    except ImportError as e:
        logger.error(str(e))
        return 1

    logger.info(f"Using: {clusterer}")

    # Run clustering
    logger.info("Running clustering...")
    labels = clusterer.fit_predict(embeddings)

    # Get and print statistics
    stats = clusterer.get_stats()
    print_cluster_stats(stats)

    # Show top clusters
    distribution = get_cluster_distribution(labels, top_n=10)
    if distribution:
        logger.info("Top 10 largest clusters:")
        for cluster_id, size in distribution:
            logger.info(f"  Cluster {cluster_id}: {size} images")

    # Create output DataFrame
    # Use media_id from metadata as image_id
    if 'media_id' in metadata.columns:
        image_ids = metadata['media_id'].tolist()
    else:
        # Fallback to index
        image_ids = [str(i) for i in range(len(labels))]

    output_df = pd.DataFrame({
        'image_id': image_ids,
        'cluster_id': labels
    })

    # Save output
    output_path = output_dir / 'image_clusters.parquet'
    output_df.to_parquet(output_path, index=False)
    logger.info(f"Saved clustering results to {output_path}")

    # Also save as CSV for easy viewing
    csv_path = output_dir / 'image_clusters.csv'
    output_df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Save clustering parameters for reproducibility
    params = clusterer.get_params()
    params['n_images'] = len(embeddings)
    params['embedding_dim'] = int(embeddings.shape[1])
    params.update(stats)

    # Save as JSON to handle nested structures (cluster_sizes dict)
    params_path = output_dir / 'clustering_params.json'
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    logger.info(f"Saved parameters to {params_path}")

    logger.info("Layer 2 (Image Clustering) complete!")
    logger.info(f"Output saved to {output_dir}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
