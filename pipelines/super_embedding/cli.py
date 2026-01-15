"""
CLI for Super Embedding computation.

Computes cluster centroids (super embeddings) and inter-cluster similarity.

Usage:
    # For image clusters (IMAGE-CENTRIC_CLUSTERING)
    python -m pipelines.super_embedding.cli \
        --embeddings-dir output/embeddings/clip/ \
        --clusters output/clusters/image_clusters.parquet \
        --cluster-type image \
        --output-dir output/super_embeddings/

    # For user clusters (CO-IMAGE)
    python -m pipelines.super_embedding.cli \
        --embeddings-dir CO-IMAGE/output/embeddings/ \
        --clusters CO-IMAGE/output/clusters/clusters.parquet \
        --cluster-type user \
        --output-dir CO-IMAGE/output/super_embeddings/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .centroid_calculator import CentroidCalculator
from .similarity_matrix import ClusterSimilarityMatrix

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_embeddings(embeddings_dir: Path):
    """Load embeddings and metadata from directory."""
    # Find embedding files
    npy_files = sorted(embeddings_dir.glob('embeddings_*.npy'))
    meta_files = sorted(embeddings_dir.glob('metadata_*.parquet'))

    if not npy_files:
        raise FileNotFoundError(f"No embedding files found in {embeddings_dir}")

    logger.info(f"Loading {len(npy_files)} embedding shards...")

    # Load all shards
    embeddings_list = []
    metadata_list = []

    for npy_file in npy_files:
        embeddings_list.append(np.load(npy_file))

    for meta_file in meta_files:
        metadata_list.append(pd.read_parquet(meta_file))

    embeddings = np.vstack(embeddings_list)
    metadata = pd.concat(metadata_list, ignore_index=True)

    # Ensure embedding_idx exists
    if 'embedding_idx' not in metadata.columns:
        metadata['embedding_idx'] = range(len(metadata))

    logger.info(f"Loaded {len(embeddings)} embeddings with shape {embeddings.shape}")
    return embeddings, metadata


def main():
    parser = argparse.ArgumentParser(
        description='Compute super embeddings (cluster centroids) and inter-cluster similarity.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--embeddings-dir', '-e',
        type=str,
        required=True,
        help='Directory containing embeddings (embeddings_*.npy and metadata_*.parquet)'
    )

    parser.add_argument(
        '--clusters', '-c',
        type=str,
        required=True,
        help='Path to cluster assignments parquet file'
    )

    parser.add_argument(
        '--cluster-type', '-t',
        type=str,
        choices=['image', 'user'],
        default='image',
        help='Type of clusters: "image" for HDBSCAN image clusters, '
             '"user" for Louvain user clusters (default: image)'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/super_embeddings/',
        help='Output directory (default: output/super_embeddings/)'
    )

    parser.add_argument(
        '--similarity-threshold',
        type=float,
        default=0.7,
        help='Similarity threshold for cluster edges (default: 0.7)'
    )

    parser.add_argument(
        '--normalize',
        action='store_true',
        default=True,
        help='L2-normalize centroids (default: True)'
    )

    parser.add_argument(
        '--no-normalize',
        action='store_true',
        help='Disable L2-normalization of centroids'
    )

    parser.add_argument(
        '--metric',
        type=str,
        choices=['cosine', 'euclidean'],
        default='cosine',
        help='Similarity metric (default: cosine)'
    )

    args = parser.parse_args()

    # Validate inputs
    embeddings_dir = Path(args.embeddings_dir)
    clusters_path = Path(args.clusters)
    output_dir = Path(args.output_dir)

    if not embeddings_dir.exists():
        logger.error(f"Embeddings directory not found: {embeddings_dir}")
        sys.exit(1)

    if not clusters_path.exists():
        logger.error(f"Clusters file not found: {clusters_path}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    normalize = args.normalize and not args.no_normalize

    logger.info("=" * 60)
    logger.info("Super Embedding Computation")
    logger.info("=" * 60)
    logger.info(f"Embeddings: {embeddings_dir}")
    logger.info(f"Clusters: {clusters_path}")
    logger.info(f"Cluster type: {args.cluster_type}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Normalize: {normalize}")
    logger.info(f"Metric: {args.metric}")
    logger.info(f"Threshold: {args.similarity_threshold}")

    # Step 1: Load embeddings and metadata
    logger.info("\nStep 1: Loading embeddings...")
    embeddings, metadata = load_embeddings(embeddings_dir)

    # Step 2: Load cluster assignments
    logger.info("\nStep 2: Loading cluster assignments...")
    clusters = pd.read_parquet(clusters_path)
    logger.info(f"Loaded {len(clusters)} cluster assignments")
    logger.info(f"Cluster columns: {clusters.columns.tolist()}")

    # Step 3: Compute centroids
    logger.info("\nStep 3: Computing cluster centroids...")
    calculator = CentroidCalculator(normalize=normalize)

    if args.cluster_type == 'image':
        centroids, centroid_metadata = calculator.compute_centroids_from_image_clusters(
            embeddings=embeddings,
            cluster_assignments=clusters,
            metadata=metadata
        )
    else:
        centroids, centroid_metadata = calculator.compute_centroids_from_user_clusters(
            embeddings=embeddings,
            metadata=metadata,
            user_clusters=clusters
        )

    if len(centroids) == 0:
        logger.error("No centroids computed. Check cluster assignments.")
        sys.exit(1)

    # Step 4: Compute similarity matrix
    logger.info("\nStep 4: Computing cluster similarity matrix...")
    similarity = ClusterSimilarityMatrix(metric=args.metric)
    sim_matrix = similarity.compute_similarity(centroids)

    # Get edges above threshold
    cluster_ids = centroid_metadata['cluster_id'].values
    edges = similarity.get_edges_above_threshold(args.similarity_threshold, cluster_ids)

    # Threshold analysis
    threshold_analysis = similarity.get_threshold_analysis()
    logger.info("Edges at various thresholds:")
    for t, count in threshold_analysis.items():
        logger.info(f"  >= {t}: {count} edges")

    # Step 5: Save outputs
    logger.info("\nStep 5: Saving outputs...")

    # Save centroids
    centroids_path = output_dir / 'cluster_centroids.npy'
    np.save(centroids_path, centroids)
    logger.info(f"Saved centroids to {centroids_path}")

    # Save centroid metadata
    meta_path = output_dir / 'centroid_metadata.parquet'
    centroid_metadata.to_parquet(meta_path, index=False)
    logger.info(f"Saved centroid metadata to {meta_path}")

    # Save similarity matrix
    sim_path = output_dir / 'cluster_similarity_matrix.npy'
    np.save(sim_path, sim_matrix)
    logger.info(f"Saved similarity matrix to {sim_path}")

    # Save edges
    edges_path = output_dir / 'cluster_edges.parquet'
    edges.to_parquet(edges_path, index=False)
    logger.info(f"Saved {len(edges)} cluster edges to {edges_path}")

    # Save parameters and stats
    params = {
        'embeddings_dir': str(embeddings_dir),
        'clusters_path': str(clusters_path),
        'cluster_type': args.cluster_type,
        'normalize': normalize,
        'metric': args.metric,
        'similarity_threshold': args.similarity_threshold,
        'centroid_stats': calculator.get_stats(),
        'similarity_stats': similarity.get_stats(),
        'threshold_analysis': {str(k): v for k, v in threshold_analysis.items()}
    }

    params_path = output_dir / 'super_embedding_params.json'
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    logger.info(f"Saved parameters to {params_path}")

    logger.info("\n" + "=" * 60)
    logger.info("Super Embedding Computation Complete!")
    logger.info(f"Clusters: {len(centroids)}")
    logger.info(f"Centroid shape: {centroids.shape}")
    logger.info(f"Edges above {args.similarity_threshold}: {len(edges)}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
