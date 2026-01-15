"""
CLI for M1 Early Fusion Embedding Generation

Generates image and text embeddings for the M1 Early Fusion pipeline.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import yaml

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: Optional[str] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'config' / 'default.yaml'

    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def generate_image_embeddings(
    input_path: str,
    output_dir: str,
    config: dict
) -> None:
    """
    Generate image embeddings using CLIP.

    Wraps CO-IMAGE CLIP encoder.
    """
    from CO_IMAGE.embeddings.image.CLIP.encoder import CLIPImageEncoder
    from CO_IMAGE.embeddings.image.CLIP.shard_manager import ShardManager

    logger.info("Generating image embeddings...")

    # Load input data
    input_df = pd.read_parquet(input_path) if input_path.endswith('.parquet') else pd.read_csv(input_path)

    # Initialize encoder
    img_config = config['embeddings']['image']
    encoder = CLIPImageEncoder(
        model_name=img_config['model_name'],
        pretrained=img_config.get('pretrained', 'openai'),
        device=img_config.get('device'),
        batch_size=img_config.get('batch_size', 32)
    )

    # Initialize shard manager
    output_path = Path(output_dir) / 'image'
    output_path.mkdir(parents=True, exist_ok=True)

    shard_manager = ShardManager(
        output_dir=output_path,
        shard_size=img_config.get('shard_size', 10000),
        embedding_dim=encoder.get_embedding_dim()
    )

    # Get image paths
    image_paths = input_df['image_path'].tolist()

    # Check for existing embeddings
    existing_ids = shard_manager.get_existing_media_ids()
    logger.info(f"Found {len(existing_ids)} existing image embeddings")

    # Encode images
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

    # Add to shard manager
    shard_manager.add_embeddings(embeddings, metadata)
    shard_manager.flush()

    logger.info(f"Generated {len(embeddings)} image embeddings")


def generate_text_embeddings(
    input_path: str,
    output_dir: str,
    config: dict
) -> None:
    """
    Generate text embeddings using BERTweet.
    """
    from M1_EARLY_FUSION.embeddings.text.encoder import BERTweetEncoder
    from M1_EARLY_FUSION.embeddings.text.preprocessor import TweetPreprocessor
    from M1_EARLY_FUSION.embeddings.text.ocr_extractor import MemeOCRExtractor
    from M1_EARLY_FUSION.embeddings.text.shard_manager import TextShardManager

    logger.info("Generating text embeddings...")

    # Load input data
    input_df = pd.read_parquet(input_path) if input_path.endswith('.parquet') else pd.read_csv(input_path)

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

    # Initialize OCR extractor if enabled
    ocr_texts = {}
    ocr_config = config['embeddings'].get('ocr', {})
    if ocr_config.get('enabled', False):
        logger.info("Extracting text from images with OCR...")
        try:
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
    output_path = Path(output_dir) / 'text'
    output_path.mkdir(parents=True, exist_ok=True)

    shard_manager = TextShardManager(
        output_dir=output_path,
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

    # Add to shard manager
    shard_manager.add_embeddings(embeddings, metadata)
    shard_manager.flush()

    logger.info(f"Generated {len(embeddings)} text embeddings")


def main():
    parser = argparse.ArgumentParser(
        description='Generate embeddings for M1 Early Fusion pipeline'
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input metadata file (CSV or Parquet)'
    )

    parser.add_argument(
        '--output', '-o',
        default='output/M1_EARLY_FUSION/embeddings',
        help='Output directory for embeddings'
    )

    parser.add_argument(
        '--config', '-c',
        default=None,
        help='Path to configuration file'
    )

    parser.add_argument(
        '--modality', '-m',
        choices=['image', 'text', 'both'],
        default='both',
        help='Which modality to generate embeddings for'
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate embeddings
    if args.modality in ('image', 'both'):
        generate_image_embeddings(args.input, args.output, config)

    if args.modality in ('text', 'both'):
        generate_text_embeddings(args.input, args.output, config)

    logger.info("Embedding generation complete!")


if __name__ == '__main__':
    main()
