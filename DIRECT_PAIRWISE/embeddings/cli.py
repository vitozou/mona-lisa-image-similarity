"""
CLI for DIRECT_PAIRWISE Pipeline - Layer 1: Embeddings

Generates image embeddings using CLIP or DINOv2 encoders.
Reuses encoder infrastructure from CO-IMAGE.

Usage:
    python -m DIRECT_PAIRWISE.embeddings.cli --input metadata.parquet --encoder clip
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .utils import (
    get_encoder,
    ENCODERS,
    ShardManager,
    read_scraper_data,
    hash_image_path,
    validate_image
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate image embeddings for DIRECT_PAIRWISE pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate CLIP embeddings (default)
    python -m DIRECT_PAIRWISE.embeddings.cli --input input/metadata.parquet

    # Generate DINOv2 embeddings
    python -m DIRECT_PAIRWISE.embeddings.cli --input input/metadata.parquet --encoder dinov2

    # Resume from previous run
    python -m DIRECT_PAIRWISE.embeddings.cli --input input/metadata.parquet --resume
        """
    )

    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path to scraper output (CSV or Parquet) with image metadata'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/embeddings',
        help='Output directory for embeddings (default: output/embeddings)'
    )

    parser.add_argument(
        '--encoder', '-e',
        type=str,
        choices=list(ENCODERS.keys()),
        default='clip',
        help='Encoder type: clip, dinov2 (default: clip)'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for encoding (default: 32)'
    )

    parser.add_argument(
        '--shard-size',
        type=int,
        default=10000,
        help='Images per shard file (default: 10000)'
    )

    parser.add_argument(
        '--device',
        type=str,
        choices=['cuda', 'cpu', 'mps'],
        default=None,
        help='Device to use. Auto-detects if not specified'
    )

    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from existing progress'
    )

    # Multi-GPU and parallel I/O options (opt-in for scaling)
    parser.add_argument(
        '--num-gpus',
        type=int,
        default=1,
        help='Number of GPUs for DataParallel (default: 1, single GPU)'
    )

    parser.add_argument(
        '--num-workers',
        type=int,
        default=0,
        help='DataLoader workers for parallel image I/O (default: 0, sequential)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        return 1

    # Create output directory (include encoder name for organization)
    # Use absolute path to avoid issues with working directory changes
    output_dir = (Path(args.output_dir) / args.encoder).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize encoder with scaling options
    logger.info(f"Initializing {args.encoder.upper()} encoder...")
    if args.num_gpus > 1:
        logger.info(f"Multi-GPU mode: {args.num_gpus} GPUs")
    if args.num_workers > 0:
        logger.info(f"Parallel I/O: {args.num_workers} workers")

    try:
        encoder = get_encoder(
            args.encoder,
            device=args.device,
            batch_size=args.batch_size,
            num_gpus=args.num_gpus,
            num_workers=args.num_workers
        )
    except Exception as e:
        logger.error(f"Failed to initialize encoder: {e}")
        return 1

    logger.info(f"Using device: {encoder.device}")

    # Read input data
    logger.info(f"Reading input from {args.input}")
    try:
        df = read_scraper_data(str(input_path))
    except Exception as e:
        logger.error(f"Failed to read input data: {e}")
        return 1

    logger.info(f"Loaded {len(df)} records")

    # Generate media_ids
    df['media_id'] = df['image_path'].apply(hash_image_path)

    # Initialize shard manager
    shard_manager = ShardManager(
        output_dir=output_dir,
        shard_size=args.shard_size,
        embedding_dim=encoder.get_embedding_dim()
    )

    # Handle resume mode
    existing_media_ids = set()
    if args.resume:
        existing_media_ids = shard_manager.get_existing_media_ids()
        if existing_media_ids:
            logger.info(f"Resume mode: found {len(existing_media_ids)} existing embeddings")
            df = df[~df['media_id'].isin(existing_media_ids)]
            logger.info(f"Remaining images to process: {len(df)}")

    if len(df) == 0:
        logger.info("No new images to process")
        return 0

    # Validate image paths
    logger.info("Validating image paths...")
    valid_mask = df['image_path'].apply(validate_image)
    df_valid = df[valid_mask].copy()
    invalid_count = len(df) - len(df_valid)
    if invalid_count > 0:
        logger.warning(f"Skipping {invalid_count} invalid images")

    if len(df_valid) == 0:
        logger.info("No valid images to process")
        return 0

    logger.info(f"Valid images to process: {len(df_valid)}")

    # Process in batches
    with tqdm(total=len(df_valid), desc=f"Encoding ({args.encoder})") as pbar:
        for batch_start in range(0, len(df_valid), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(df_valid))
            batch_df = df_valid.iloc[batch_start:batch_end]

            # Get image paths
            image_paths = batch_df['image_path'].tolist()

            try:
                # Encode images
                embeddings = encoder.encode_images(
                    image_paths,
                    batch_size=len(image_paths),
                    normalize=True
                )

                # Prepare metadata
                metadata = []
                for idx, row in batch_df.iterrows():
                    meta = {
                        'media_id': row['media_id'],
                        'user_id': str(row['user_id']),
                        'post_id': str(row['post_id']),
                        'timestamp_utc': str(row['timestamp_utc']),
                        'image_path': str(row['image_path']),
                    }
                    # Add image_url if present
                    if 'image_url' in row and pd.notna(row['image_url']):
                        meta['image_url'] = str(row['image_url'])
                    else:
                        meta['image_url'] = None

                    metadata.append(meta)

                # Add to shard manager
                shard_manager.add_embeddings(embeddings, metadata)

                pbar.update(len(image_paths))

            except Exception as e:
                logger.error(f"Error processing batch: {e}")
                pbar.update(len(batch_df))
                continue

    # Flush remaining data
    logger.info("Flushing remaining data to disk...")
    shard_manager.flush()

    logger.info(f"Embedding generation complete!")
    logger.info(f"Output saved to {output_dir}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
