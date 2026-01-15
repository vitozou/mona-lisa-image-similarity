"""
M2 Late Fusion Pipeline Runner

Main entry point for running the complete M2 Late Fusion pipeline:
1. Generate image embeddings (CLIP) - reuses CO-IMAGE
2. Generate text embeddings (BERTweet) - reuses EARLY_FUSION
3. Image similarity search (FAISS) - reuses CO-IMAGE
4. Text similarity search (FAISS) - reuses CO-IMAGE
5. Late fusion (combine scores)
6. Graph construction - reuses CO-IMAGE
7. Clustering (Leiden) - reuses CO-IMAGE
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
    Run the complete M2 Late Fusion pipeline.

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
    # STEP 1: Generate Image Embeddings
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 1: Generating image embeddings...")
    logger.info("=" * 60)

    image_emb_dir = output_path / 'embeddings' / 'image'
    image_emb_file = image_emb_dir / 'embeddings_0000.npy'

    if skip_existing and image_emb_file.exists():
        logger.info("Image embeddings already exist, skipping...")
    else:
        try:
            # Import CO-IMAGE encoder
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from CO_IMAGE.embeddings.image.CLIP.encoder import CLIPImageEncoder
            from CO_IMAGE.embeddings.image.CLIP.shard_manager import ShardManager

            img_config = config['embeddings']['image']
            encoder = CLIPImageEncoder(
                model_name=img_config['model_name'],
                pretrained=img_config.get('pretrained', 'openai'),
                device=img_config.get('device'),
                batch_size=img_config.get('batch_size', 32)
            )

            image_emb_dir.mkdir(parents=True, exist_ok=True)
            shard_manager = ShardManager(
                output_dir=image_emb_dir,
                shard_size=img_config.get('shard_size', 10000),
                embedding_dim=encoder.get_embedding_dim()
            )

            # Encode images
            image_paths = input_df['image_path'].tolist()
            embeddings = encoder.encode_images(image_paths)

            # Prepare metadata
            metadata = []
            for idx, row in input_df.iterrows():
                metadata.append({
                    'media_id': str(row.get('media_id', row.get('post_id'))),
                    'user_id': str(row['user_id']),
                    'post_id': str(row['post_id']),
                    'image_path': str(row['image_path']),
                    'timestamp_utc': str(row.get('timestamp_utc', ''))
                })

            shard_manager.add_embeddings(embeddings, metadata)
            shard_manager.flush()

            logger.info(f"Generated {len(embeddings)} image embeddings")

        except ImportError as e:
            logger.error(f"Could not import CO-IMAGE: {e}")
            logger.error("Please ensure CO-IMAGE is installed and accessible")
            return

    # =========================================================================
    # STEP 2: Generate Text Embeddings
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 2: Generating text embeddings...")
    logger.info("=" * 60)

    text_emb_dir = output_path / 'embeddings' / 'text'
    text_emb_file = text_emb_dir / 'text_embeddings_0000.npy'

    if skip_existing and text_emb_file.exists():
        logger.info("Text embeddings already exist, skipping...")
    else:
        try:
            # Import from EARLY_FUSION
            from EARLY_FUSION.embeddings.text.encoder import BERTweetEncoder
            from EARLY_FUSION.embeddings.text.preprocessor import TweetPreprocessor
            from EARLY_FUSION.embeddings.text.shard_manager import TextShardManager

            # Initialize preprocessor
            preproc_config = config['embeddings']['preprocessing']
            preprocessor = TweetPreprocessor(
                demojize=preproc_config.get('demojize', True),
                normalize_mentions=preproc_config.get('normalize_mentions', True),
                remove_urls=preproc_config.get('remove_urls', True),
                keep_hashtags=preproc_config.get('keep_hashtags', True),
                lowercase=preproc_config.get('lowercase', False),
                meme_separator=preproc_config.get('meme_separator', ' [MEME] ')
            )

            # OCR extraction (optional)
            ocr_texts = {}
            ocr_config = config['embeddings'].get('ocr', {})
            if ocr_config.get('enabled', False):
                logger.info("Extracting text from images with OCR...")
                try:
                    from EARLY_FUSION.embeddings.text.ocr_extractor import MemeOCRExtractor

                    ocr = MemeOCRExtractor(
                        engine=ocr_config.get('engine', 'tesseract'),
                        languages=ocr_config.get('languages', ['en']),
                        min_confidence=ocr_config.get('min_confidence', 0.5),
                        preprocess_image=ocr_config.get('preprocess_image', True),
                        cache_dir=ocr_config.get('cache_dir')
                    )
                    image_paths = input_df['image_path'].tolist()
                    ocr_texts = ocr.extract_batch(image_paths)
                except Exception as e:
                    logger.warning(f"OCR extraction failed: {e}. Continuing without OCR.")

            # Preprocess texts
            texts = input_df['text'].fillna('').tolist()
            ocr_list = [ocr_texts.get(str(p)) for p in input_df['image_path']]
            processed_texts = preprocessor.get_processed_texts(texts, ocr_list)

            # Initialize encoder
            text_config = config['embeddings']['text']
            encoder = BERTweetEncoder(
                model_name=text_config.get('model_name', 'vinai/bertweet-base'),
                device=text_config.get('device'),
                batch_size=text_config.get('batch_size', 64),
                pooling=text_config.get('pooling', 'cls'),
                max_length=text_config.get('max_length', 128)
            )

            # Initialize shard manager
            text_emb_dir.mkdir(parents=True, exist_ok=True)
            shard_manager = TextShardManager(
                output_dir=text_emb_dir,
                shard_size=text_config.get('shard_size', 10000),
                embedding_dim=encoder.get_embedding_dim()
            )

            # Encode texts
            embeddings = encoder.encode_texts(processed_texts, show_progress=True)

            # Prepare metadata
            metadata = []
            for idx, row in input_df.iterrows():
                metadata.append({
                    'post_id': str(row['post_id']),
                    'user_id': str(row['user_id']),
                    'processed_text': processed_texts[idx],
                    'original_text': texts[idx],
                    'timestamp_utc': str(row.get('timestamp_utc', ''))
                })

            shard_manager.add_embeddings(embeddings, metadata)
            shard_manager.flush()

            logger.info(f"Generated {len(embeddings)} text embeddings")

        except ImportError as e:
            logger.error(f"Could not import EARLY_FUSION: {e}")
            logger.error("Please ensure EARLY_FUSION is installed and accessible")
            return

    # =========================================================================
    # STEP 3: Image Similarity Search
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 3: Image similarity search...")
    logger.info("=" * 60)

    image_pairs_dir = output_path / 'similarity' / 'image'
    image_pairs_file = image_pairs_dir / 'image_pairs.parquet'

    if skip_existing and image_pairs_file.exists():
        logger.info("Image pairs already exist, skipping...")
    else:
        image_pairs_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Running image similarity search using CO-IMAGE FAISS...")
        logger.info(f"  Input: {image_emb_dir}")
        logger.info(f"  Output: {image_pairs_dir}")
        logger.info("")
        logger.info("Run manually:")
        logger.info(f"  python -m CO_IMAGE.similarity_search.FAISS_FlatIP.cli \\")
        logger.info(f"    --embeddings-dir {image_emb_dir} \\")
        logger.info(f"    --output-dir {image_pairs_dir} \\")
        logger.info(f"    --threshold {config['similarity_search']['image_track']['threshold']} \\")
        logger.info(f"    --save-image-edges")

    # =========================================================================
    # STEP 4: Text Similarity Search
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 4: Text similarity search...")
    logger.info("=" * 60)

    text_pairs_dir = output_path / 'similarity' / 'text'
    text_pairs_file = text_pairs_dir / 'text_pairs.parquet'

    if skip_existing and text_pairs_file.exists():
        logger.info("Text pairs already exist, skipping...")
    else:
        text_pairs_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Running text similarity search using CO-IMAGE FAISS...")
        logger.info(f"  Input: {text_emb_dir}")
        logger.info(f"  Output: {text_pairs_dir}")
        logger.info("")
        logger.info("Run manually:")
        logger.info(f"  python -m CO_IMAGE.similarity_search.FAISS_FlatIP.cli \\")
        logger.info(f"    --embeddings-dir {text_emb_dir} \\")
        logger.info(f"    --output-dir {text_pairs_dir} \\")
        logger.info(f"    --threshold {config['similarity_search']['text_track']['threshold']} \\")
        logger.info(f"    --save-image-edges")

    # =========================================================================
    # STEP 5: Late Fusion (Combine Scores)
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 5: Late fusion (combining scores)...")
    logger.info("=" * 60)

    fused_dir = output_path / 'similarity' / 'fused'
    fused_file = fused_dir / 'fused_pairs.parquet'

    if skip_existing and fused_file.exists():
        logger.info("Fused pairs already exist, skipping...")
    else:
        from LATE_FUSION.fusion.score_combiner import LateFusionCombiner

        # Load image pairs if they exist
        image_pairs = None
        if image_pairs_file.exists():
            image_pairs = pd.read_parquet(image_pairs_file)
            logger.info(f"Loaded {len(image_pairs)} image pairs")
        else:
            logger.warning(f"Image pairs not found: {image_pairs_file}")
            logger.warning("Run Step 3 first or continue without image track")

        # Load text pairs if they exist
        text_pairs = None
        if text_pairs_file.exists():
            text_pairs = pd.read_parquet(text_pairs_file)
            logger.info(f"Loaded {len(text_pairs)} text pairs")
        else:
            logger.warning(f"Text pairs not found: {text_pairs_file}")
            logger.warning("Run Step 4 first or continue without text track")

        if image_pairs is None and text_pairs is None:
            logger.error("No pairs available for fusion. Run Steps 3 and 4 first.")
        else:
            # Initialize combiner
            fusion_config = config['fusion']
            combiner = LateFusionCombiner(
                fusion_method=fusion_config.get('method', 'weighted_avg'),
                alpha=fusion_config.get('alpha', 0.5),
                image_threshold=config['similarity_search']['image_track']['threshold'],
                text_threshold=config['similarity_search']['text_track']['threshold']
            )

            # Combine pairs
            fused_pairs = combiner.combine_pair_dataframes(
                image_pairs,
                text_pairs,
                join_on='post_id'
            )

            if len(fused_pairs) > 0:
                fused_dir.mkdir(parents=True, exist_ok=True)
                fused_pairs.to_parquet(fused_file, index=False)
                logger.info(f"Saved {len(fused_pairs)} fused pairs to {fused_file}")

                # Log statistics
                stats = combiner.get_statistics(fused_pairs)
                logger.info(f"Fusion statistics: {stats}")
            else:
                logger.warning("No fused pairs generated")

    # =========================================================================
    # STEP 6-7: Graph Construction & Clustering
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEPS 6-7: Graph construction and clustering...")
    logger.info("=" * 60)
    logger.info("These steps reuse CO-IMAGE components.")
    logger.info("Run the following commands to complete the pipeline:")
    logger.info("")
    logger.info(f"  # Graph Construction")
    logger.info(f"  python -m CO_IMAGE.graphs.cli \\")
    logger.info(f"    --pairs-dir {fused_dir}")
    logger.info("")
    logger.info(f"  # Clustering")
    logger.info(f"  python -m CO_IMAGE.clustering.cli \\")
    logger.info(f"    --edges-dir {output_path / 'graphs'}")

    logger.info("=" * 60)
    logger.info("M2 Late Fusion pipeline complete!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Run M2 Late Fusion pipeline'
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input metadata file (CSV or Parquet)'
    )

    parser.add_argument(
        '--output', '-o',
        default='output/LATE_FUSION',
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
