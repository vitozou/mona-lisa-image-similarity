"""
M3 CLIP Cross-Modal Pipeline Runner

Main entry point for running the complete M3 CLIP Cross-Modal pipeline:
1. Encode images with CLIP (768-dim)
2. Encode texts with CLIP (same 768-dim space!)
3. Build unified index with type tracking
4. Find similar pairs with match type filtering
5. Graph construction (reuse CO-IMAGE)
6. Clustering (reuse CO-IMAGE)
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


def run_pipeline(
    input_path: str,
    output_dir: str,
    config: dict,
    skip_existing: bool = True
) -> None:
    """
    Run the complete M3 CLIP Cross-Modal pipeline.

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
    # STEP 1: Encode Images with CLIP
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 1: Encoding images with CLIP...")
    logger.info("=" * 60)

    emb_dir = output_path / 'embeddings'
    image_emb_file = emb_dir / 'image_embeddings.npy'
    image_meta_file = emb_dir / 'image_metadata.parquet'

    if skip_existing and image_emb_file.exists():
        logger.info("Image embeddings already exist, loading...")
        image_embeddings = np.load(image_emb_file)
        image_metadata = pd.read_parquet(image_meta_file)
    else:
        from CLIP_CROSSMODAL.embeddings.clip_unified import UnifiedCLIPEncoder

        emb_config = config['embeddings']
        encoder = UnifiedCLIPEncoder(
            model_name=emb_config['model_name'],
            pretrained=emb_config.get('pretrained', 'openai'),
            device=emb_config.get('device'),
            batch_size=emb_config.get('batch_size', 32)
        )

        # Encode images
        image_paths = input_df['image_path'].tolist()
        image_embeddings = encoder.encode_images(image_paths, show_progress=True)

        # Prepare metadata
        image_metadata = input_df[['post_id', 'user_id', 'image_path']].copy()
        if 'timestamp_utc' in input_df.columns:
            image_metadata['timestamp_utc'] = input_df['timestamp_utc']

        # Save
        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(image_emb_file, image_embeddings)
        image_metadata.to_parquet(image_meta_file, index=False)

        logger.info(f"Saved {len(image_embeddings)} image embeddings")

    # =========================================================================
    # STEP 2: Encode Texts with CLIP
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 2: Encoding texts with CLIP (same space as images!)...")
    logger.info("=" * 60)

    text_emb_file = emb_dir / 'text_embeddings.npy'
    text_meta_file = emb_dir / 'text_metadata.parquet'

    if skip_existing and text_emb_file.exists():
        logger.info("Text embeddings already exist, loading...")
        text_embeddings = np.load(text_emb_file)
        text_metadata = pd.read_parquet(text_meta_file)
    else:
        from CLIP_CROSSMODAL.embeddings.clip_unified import UnifiedCLIPEncoder

        emb_config = config['embeddings']
        encoder = UnifiedCLIPEncoder(
            model_name=emb_config['model_name'],
            pretrained=emb_config.get('pretrained', 'openai'),
            device=emb_config.get('device'),
            batch_size=emb_config.get('batch_size', 32)
        )

        # Encode texts (CLIP has 77 token limit)
        texts = input_df['text'].fillna('').tolist()
        text_embeddings = encoder.encode_texts(texts, show_progress=True)

        # Prepare metadata
        text_metadata = input_df[['post_id', 'user_id', 'text']].copy()
        if 'timestamp_utc' in input_df.columns:
            text_metadata['timestamp_utc'] = input_df['timestamp_utc']

        # Save
        np.save(text_emb_file, text_embeddings)
        text_metadata.to_parquet(text_meta_file, index=False)

        logger.info(f"Saved {len(text_embeddings)} text embeddings")

    # =========================================================================
    # STEP 3: Build Unified Index
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 3: Building unified cross-modal index...")
    logger.info("=" * 60)

    index_dir = output_path / 'index'
    index_file = index_dir / 'unified_index.faiss'

    if skip_existing and index_file.exists():
        logger.info("Unified index already exists, loading...")
        from CLIP_CROSSMODAL.similarity_search.unified_index import UnifiedCrossModalIndex
        unified_index = UnifiedCrossModalIndex.load(index_dir)
    else:
        from CLIP_CROSSMODAL.similarity_search.unified_index import UnifiedCrossModalIndex

        search_config = config['similarity_search']
        unified_index = UnifiedCrossModalIndex(
            embedding_dim=config['embeddings'].get('embedding_dim', 768),
            cross_modal_threshold=search_config.get('cross_modal_threshold', 0.25),
            within_modal_threshold=search_config.get('within_modal_threshold', 0.80)
        )

        # Parse timestamps if available
        image_timestamps = None
        text_timestamps = None
        if 'timestamp_utc' in image_metadata.columns:
            image_timestamps = pd.to_datetime(image_metadata['timestamp_utc']).tolist()
            text_timestamps = pd.to_datetime(text_metadata['timestamp_utc']).tolist()

        # Add image embeddings
        unified_index.add_embeddings(
            embeddings=image_embeddings,
            post_ids=image_metadata['post_id'].astype(str).tolist(),
            user_ids=image_metadata['user_id'].astype(str).tolist(),
            modality_type='image',
            timestamps=image_timestamps
        )

        # Add text embeddings
        unified_index.add_embeddings(
            embeddings=text_embeddings,
            post_ids=text_metadata['post_id'].astype(str).tolist(),
            user_ids=text_metadata['user_id'].astype(str).tolist(),
            modality_type='text',
            timestamps=text_timestamps
        )

        # Save index
        unified_index.save(index_dir)

        # Log statistics
        stats = unified_index.get_statistics()
        logger.info(f"Index statistics: {stats}")

    # =========================================================================
    # STEP 4: Find Similar Pairs
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 4: Finding similar pairs with match type filtering...")
    logger.info("=" * 60)

    pairs_dir = output_path / 'similarity'
    pairs_file = pairs_dir / 'pairs.parquet'

    if skip_existing and pairs_file.exists():
        logger.info("Pairs already exist, skipping...")
    else:
        search_config = config['similarity_search']

        # Parse match types
        match_types = search_config.get('match_types', 'all')
        if isinstance(match_types, str):
            match_types = [match_types]

        # Find all pairs
        pairs_df = unified_index.find_all_pairs(
            match_types=match_types,
            k=search_config.get('top_k', 50),
            time_window_hours=search_config.get('time_window_hours'),
            show_progress=True
        )

        if len(pairs_df) > 0:
            pairs_dir.mkdir(parents=True, exist_ok=True)
            pairs_df.to_parquet(pairs_file, index=False)
            logger.info(f"Saved {len(pairs_df)} pairs to {pairs_file}")

            # Log match type breakdown
            if 'match_type' in pairs_df.columns:
                match_counts = pairs_df['match_type'].value_counts()
                logger.info(f"Match type breakdown:\n{match_counts}")

                # Save breakdown
                match_counts.to_frame().to_parquet(
                    pairs_dir / 'match_type_breakdown.parquet'
                )
        else:
            logger.warning("No pairs found!")

    # =========================================================================
    # STEP 5-6: Graph Construction & Clustering
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEPS 5-6: Graph construction and clustering...")
    logger.info("=" * 60)
    logger.info("These steps reuse CO-IMAGE components.")
    logger.info("Run the following commands to complete the pipeline:")
    logger.info("")
    logger.info(f"  # Graph Construction")
    logger.info(f"  python -m CO_IMAGE.graphs.cli \\")
    logger.info(f"    --pairs-dir {pairs_dir}")
    logger.info("")
    logger.info(f"  # Clustering")
    logger.info(f"  python -m CO_IMAGE.clustering.cli \\")
    logger.info(f"    --edges-dir {output_path / 'graphs'}")

    logger.info("=" * 60)
    logger.info("M3 CLIP Cross-Modal pipeline complete!")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Key outputs:")
    logger.info(f"  - Image embeddings: {image_emb_file}")
    logger.info(f"  - Text embeddings: {text_emb_file}")
    logger.info(f"  - Unified index: {index_dir}")
    logger.info(f"  - Similar pairs: {pairs_file}")
    logger.info("")
    logger.info("Check the 'match_type' column in pairs.parquet to see")
    logger.info("cross-modal matches (image↔text) - M3's unique capability!")


def main():
    parser = argparse.ArgumentParser(
        description='Run M3 CLIP Cross-Modal pipeline'
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input metadata file (CSV or Parquet)'
    )

    parser.add_argument(
        '--output', '-o',
        default='output/CLIP_CROSSMODAL',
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
