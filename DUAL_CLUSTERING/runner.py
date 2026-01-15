"""
M4 Dual Clustering Pipeline Runner

Main entry point for running the complete M4 Dual Clustering pipeline:
1. Run Image Pipeline (encode → FAISS → graph → cluster)
2. Run Text Pipeline (encode → FAISS → graph → cluster)
3. Match Clusters (by user overlap)
4. Apply Intersection Rule (AND/OR/Weighted)
5. Output Final Clusters
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional
import yaml

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: Optional[str] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / 'config' / 'default.yaml'

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_image_pipeline(
    input_df: pd.DataFrame,
    output_dir: Path,
    config: dict,
    skip_existing: bool = True
) -> pd.DataFrame:
    """
    Run the image pipeline (reuses CO-IMAGE components).

    Args:
        input_df: Input DataFrame with image_path, user_id, post_id columns
        output_dir: Output directory for image pipeline
        config: Image pipeline configuration
        skip_existing: Whether to skip if output exists

    Returns:
        DataFrame with user cluster assignments
    """
    logger.info("=" * 60)
    logger.info("STEP 1: Running Image Pipeline...")
    logger.info("=" * 60)

    clusters_file = output_dir / 'clusters' / 'image_clusters.parquet'

    if skip_existing and clusters_file.exists():
        logger.info("Image clusters already exist, loading...")
        return pd.read_parquet(clusters_file)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1.1: Generate image embeddings
    emb_dir = output_dir / 'embeddings'
    emb_file = emb_dir / 'image_embeddings.npy'
    meta_file = emb_dir / 'image_metadata.parquet'

    if skip_existing and emb_file.exists():
        logger.info("Image embeddings exist, loading...")
        embeddings = np.load(emb_file)
        metadata = pd.read_parquet(meta_file)
    else:
        from EARLY_FUSION.embeddings.image.wrapper import ImageEncoderWrapper

        emb_config = config['embeddings']
        encoder = ImageEncoderWrapper(
            encoder_type=emb_config.get('encoder', 'clip'),
            model_name=emb_config.get('model_name', 'ViT-L/14'),
            pretrained=emb_config.get('pretrained', 'openai'),
            device=emb_config.get('device'),
            batch_size=emb_config.get('batch_size', 32)
        )

        image_paths = input_df['image_path'].tolist()
        embeddings = encoder.encode_batch(image_paths, show_progress=True)

        metadata = input_df[['post_id', 'user_id', 'image_path']].copy()
        if 'timestamp_utc' in input_df.columns:
            metadata['timestamp_utc'] = input_df['timestamp_utc']

        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_file, embeddings)
        metadata.to_parquet(meta_file, index=False)

        logger.info(f"Saved {len(embeddings)} image embeddings")

    # Step 1.2: Find similar pairs
    pairs_dir = output_dir / 'similarity'
    pairs_file = pairs_dir / 'pairs.parquet'

    if skip_existing and pairs_file.exists():
        logger.info("Image pairs exist, loading...")
        pairs_df = pd.read_parquet(pairs_file)
    else:
        from DUAL_CLUSTERING.utils.faiss_index import SimpleFAISSIndex

        search_config = config['similarity_search']
        index = SimpleFAISSIndex(
            embedding_dim=embeddings.shape[1],
            index_type=search_config.get('index_type', 'FlatIP')
        )

        index.add_embeddings(
            embeddings=embeddings,
            post_ids=metadata['post_id'].astype(str).tolist(),
            user_ids=metadata['user_id'].astype(str).tolist()
        )

        pairs_df = index.find_all_pairs(
            threshold=search_config.get('threshold', 0.85),
            k=search_config.get('top_k', 50),
            show_progress=True
        )

        pairs_dir.mkdir(parents=True, exist_ok=True)
        pairs_df.to_parquet(pairs_file, index=False)
        logger.info(f"Found {len(pairs_df)} image pairs")

    # Step 1.3: Build user graph
    graph_dir = output_dir / 'graphs'
    edges_file = graph_dir / 'edges.parquet'

    if skip_existing and edges_file.exists():
        logger.info("Image graph exists, loading...")
        edges_df = pd.read_parquet(edges_file)
    else:
        from DUAL_CLUSTERING.utils.graph_builder import SimpleGraphBuilder

        graph_config = config.get('graph', {})
        graph_builder = SimpleGraphBuilder(
            min_matches=graph_config.get('min_matches', 2),
            weight_method=graph_config.get('weight_method', 'combined')
        )

        edges_df = graph_builder.build_from_pairs(pairs_df)

        graph_dir.mkdir(parents=True, exist_ok=True)
        edges_df.to_parquet(edges_file, index=False)
        logger.info(f"Built graph with {len(edges_df)} edges")

    # Step 1.4: Cluster users
    clusters_dir = output_dir / 'clusters'

    if skip_existing and clusters_file.exists():
        logger.info("Image clusters exist, loading...")
        clusters_df = pd.read_parquet(clusters_file)
    else:
        from DUAL_CLUSTERING.utils.clustering import SimpleLeidenClustering

        cluster_config = config.get('clustering', {})
        clusterer = SimpleLeidenClustering(
            resolution=cluster_config.get('resolution', 1.0)
        )

        clusters_df = clusterer.fit(edges_df)

        clusters_dir.mkdir(parents=True, exist_ok=True)
        clusters_df.to_parquet(clusters_file, index=False)
        logger.info(f"Found {clusters_df['cluster_id'].nunique()} image clusters")

    return clusters_df


def run_text_pipeline(
    input_df: pd.DataFrame,
    output_dir: Path,
    config: dict,
    skip_existing: bool = True
) -> pd.DataFrame:
    """
    Run the text pipeline (reuses EARLY_FUSION text components).

    Args:
        input_df: Input DataFrame with text, user_id, post_id columns
        output_dir: Output directory for text pipeline
        config: Text pipeline configuration
        skip_existing: Whether to skip if output exists

    Returns:
        DataFrame with user cluster assignments
    """
    logger.info("=" * 60)
    logger.info("STEP 2: Running Text Pipeline...")
    logger.info("=" * 60)

    clusters_file = output_dir / 'clusters' / 'text_clusters.parquet'

    if skip_existing and clusters_file.exists():
        logger.info("Text clusters already exist, loading...")
        return pd.read_parquet(clusters_file)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 2.1: Generate text embeddings
    emb_dir = output_dir / 'embeddings'
    emb_file = emb_dir / 'text_embeddings.npy'
    meta_file = emb_dir / 'text_metadata.parquet'

    if skip_existing and emb_file.exists():
        logger.info("Text embeddings exist, loading...")
        embeddings = np.load(emb_file)
        metadata = pd.read_parquet(meta_file)
    else:
        from EARLY_FUSION.embeddings.text.encoder import BERTweetEncoder

        emb_config = config['embeddings']
        encoder = BERTweetEncoder(
            model_name=emb_config.get('model_name', 'vinai/bertweet-base'),
            device=emb_config.get('device'),
            batch_size=emb_config.get('batch_size', 64)
        )

        texts = input_df['text'].fillna('').tolist()
        embeddings = encoder.encode_batch(texts, show_progress=True)

        metadata = input_df[['post_id', 'user_id', 'text']].copy()
        if 'timestamp_utc' in input_df.columns:
            metadata['timestamp_utc'] = input_df['timestamp_utc']

        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_file, embeddings)
        metadata.to_parquet(meta_file, index=False)

        logger.info(f"Saved {len(embeddings)} text embeddings")

    # Step 2.2: Find similar pairs
    pairs_dir = output_dir / 'similarity'
    pairs_file = pairs_dir / 'pairs.parquet'

    if skip_existing and pairs_file.exists():
        logger.info("Text pairs exist, loading...")
        pairs_df = pd.read_parquet(pairs_file)
    else:
        from DUAL_CLUSTERING.utils.faiss_index import SimpleFAISSIndex

        search_config = config['similarity_search']
        index = SimpleFAISSIndex(
            embedding_dim=embeddings.shape[1],
            index_type=search_config.get('index_type', 'FlatIP')
        )

        index.add_embeddings(
            embeddings=embeddings,
            post_ids=metadata['post_id'].astype(str).tolist(),
            user_ids=metadata['user_id'].astype(str).tolist()
        )

        pairs_df = index.find_all_pairs(
            threshold=search_config.get('threshold', 0.80),
            k=search_config.get('top_k', 50),
            show_progress=True
        )

        pairs_dir.mkdir(parents=True, exist_ok=True)
        pairs_df.to_parquet(pairs_file, index=False)
        logger.info(f"Found {len(pairs_df)} text pairs")

    # Step 2.3: Build user graph
    graph_dir = output_dir / 'graphs'
    edges_file = graph_dir / 'edges.parquet'

    if skip_existing and edges_file.exists():
        logger.info("Text graph exists, loading...")
        edges_df = pd.read_parquet(edges_file)
    else:
        from DUAL_CLUSTERING.utils.graph_builder import SimpleGraphBuilder

        graph_config = config.get('graph', {})
        graph_builder = SimpleGraphBuilder(
            min_matches=graph_config.get('min_matches', 2),
            weight_method=graph_config.get('weight_method', 'combined')
        )

        edges_df = graph_builder.build_from_pairs(pairs_df)

        graph_dir.mkdir(parents=True, exist_ok=True)
        edges_df.to_parquet(edges_file, index=False)
        logger.info(f"Built graph with {len(edges_df)} edges")

    # Step 2.4: Cluster users
    clusters_dir = output_dir / 'clusters'

    if skip_existing and clusters_file.exists():
        logger.info("Text clusters exist, loading...")
        clusters_df = pd.read_parquet(clusters_file)
    else:
        from DUAL_CLUSTERING.utils.clustering import SimpleLeidenClustering

        cluster_config = config.get('clustering', {})
        clusterer = SimpleLeidenClustering(
            resolution=cluster_config.get('resolution', 1.0)
        )

        clusters_df = clusterer.fit(edges_df)

        clusters_dir.mkdir(parents=True, exist_ok=True)
        clusters_df.to_parquet(clusters_file, index=False)
        logger.info(f"Found {clusters_df['cluster_id'].nunique()} text clusters")

    return clusters_df


def run_pipeline(
    input_path: str,
    output_dir: str,
    config: dict,
    skip_existing: bool = True
) -> None:
    """
    Run the complete M4 Dual Clustering pipeline.

    Args:
        input_path: Path to input metadata file (CSV or Parquet)
        output_dir: Output directory
        config: Configuration dictionary
        skip_existing: Whether to skip steps with existing output
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load input data
    logger.info(f"Loading input data from {input_path}")
    if input_path.endswith('.parquet'):
        input_df = pd.read_parquet(input_path)
    else:
        input_df = pd.read_csv(input_path)

    logger.info(f"Loaded {len(input_df)} records")

    # =========================================================================
    # STEP 1: Run Image Pipeline
    # =========================================================================
    image_output_dir = output_path / 'image_pipeline'
    image_clusters = run_image_pipeline(
        input_df,
        image_output_dir,
        config['image_pipeline'],
        skip_existing
    )

    # =========================================================================
    # STEP 2: Run Text Pipeline
    # =========================================================================
    text_output_dir = output_path / 'text_pipeline'
    text_clusters = run_text_pipeline(
        input_df,
        text_output_dir,
        config['text_pipeline'],
        skip_existing
    )

    # =========================================================================
    # STEP 3: Match Clusters Between Pipelines
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 3: Matching clusters between pipelines...")
    logger.info("=" * 60)

    from DUAL_CLUSTERING.intersection.cluster_matcher import ClusterMatcher

    intersection_config = config['intersection']
    matcher = ClusterMatcher(
        overlap_threshold=intersection_config.get('overlap_threshold', 0.5),
        overlap_metric=intersection_config.get('overlap_metric', 'jaccard')
    )

    matched_clusters = matcher.match_clusters(image_clusters, text_clusters)

    intersection_dir = output_path / 'intersection'
    intersection_dir.mkdir(parents=True, exist_ok=True)

    if len(matched_clusters) > 0:
        matched_clusters.to_parquet(
            intersection_dir / 'matched_clusters.parquet',
            index=False
        )
        logger.info(f"Found {len(matched_clusters)} matching cluster pairs")

        # Get matching statistics
        match_stats = matcher.get_statistics(
            image_clusters, text_clusters, matched_clusters
        )
        logger.info(f"Matching statistics: {match_stats}")
    else:
        logger.warning("No matching clusters found between pipelines!")

    # =========================================================================
    # STEP 4: Apply Intersection Rule
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 4: Applying intersection rule...")
    logger.info("=" * 60)

    from DUAL_CLUSTERING.intersection.intersection_rules import IntersectionRules

    rules = IntersectionRules(
        rule=intersection_config.get('rule', 'strict_and'),
        weight_image=intersection_config.get('weight_image', 0.5),
        min_cluster_size=intersection_config.get('min_cluster_size', 3)
    )

    intersection_result = rules.apply(image_clusters, text_clusters)

    if len(intersection_result) > 0:
        # Save intersection evidence
        intersection_result.to_parquet(
            intersection_dir / 'intersection_evidence.parquet',
            index=False
        )

        # Create final cluster assignments
        final_clusters = rules.create_final_clusters(
            intersection_result,
            image_clusters,
            text_clusters
        )

        if len(final_clusters) > 0:
            final_clusters.to_parquet(
                intersection_dir / 'final_clusters.parquet',
                index=False
            )

            # Save cluster summary
            cluster_summary = final_clusters.groupby('final_cluster_id').agg({
                'user_id': 'count',
                'final_score': 'mean',
                'evidence': lambda x: x.value_counts().to_dict()
            }).reset_index()
            cluster_summary.columns = ['cluster_id', 'size', 'avg_score', 'evidence_breakdown']
            cluster_summary.to_parquet(
                intersection_dir / 'cluster_summary.parquet',
                index=False
            )

            logger.info(f"Created {len(cluster_summary)} final clusters")
        else:
            logger.warning("No final clusters after size filtering")

        # Log intersection statistics
        int_stats = rules.get_statistics(intersection_result)
        logger.info(f"Intersection statistics: {int_stats}")
    else:
        logger.warning("No users passed intersection rule!")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    logger.info("=" * 60)
    logger.info("M4 Dual Clustering Pipeline Complete!")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Key outputs:")
    logger.info(f"  - Image pipeline: {image_output_dir}")
    logger.info(f"  - Text pipeline: {text_output_dir}")
    logger.info(f"  - Intersection results: {intersection_dir}")
    logger.info("")
    logger.info(f"Intersection rule used: {intersection_config.get('rule', 'strict_and')}")
    logger.info("")
    logger.info("Final clusters contain users who are coordinated according to")
    logger.info("the specified intersection rule (AND/OR/Weighted).")


def main():
    parser = argparse.ArgumentParser(
        description='Run M4 Dual Clustering pipeline'
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input metadata file (CSV or Parquet)'
    )

    parser.add_argument(
        '--output', '-o',
        default='output/DUAL_CLUSTERING',
        help='Output directory'
    )

    parser.add_argument(
        '--config', '-c',
        default=None,
        help='Path to configuration file'
    )

    parser.add_argument(
        '--no-skip',
        action='store_true',
        help='Do not skip existing outputs (regenerate everything)'
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Run pipeline
    run_pipeline(
        args.input,
        args.output,
        config,
        skip_existing=not args.no_skip
    )


if __name__ == '__main__':
    main()
