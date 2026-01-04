"""
CLI for EXACT_HASH Pipeline - Layer 1: Cryptographic Hashing

Computes MD5 or SHA256 hashes for exact image matching.
Only detects byte-identical copies.

Usage:
    python -m EXACT_HASH.hashing.cli --input input/metadata.parquet --algorithm md5
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .hasher import CryptoHasher, ALGORITHMS
from .utils import read_scraper_data, validate_image, hash_image_path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Compute cryptographic hashes for exact image matching.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Hash images using MD5 (default, faster)
    python -m EXACT_HASH.hashing.cli --input input/metadata.parquet

    # Hash images using SHA256 (slower, more secure)
    python -m EXACT_HASH.hashing.cli --input input/metadata.parquet --algorithm sha256

    # Resume from previous run
    python -m EXACT_HASH.hashing.cli --input input/metadata.parquet --resume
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
        default='output/hashes',
        help='Output directory for hash files (default: output/hashes)'
    )

    parser.add_argument(
        '--algorithm', '-a',
        type=str,
        choices=list(ALGORITHMS.keys()),
        default='md5',
        help='Hash algorithm: md5, sha256 (default: md5)'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=100,
        help='Processing batch size (default: 100)'
    )

    parser.add_argument(
        '--shard-size',
        type=int,
        default=10000,
        help='Records per shard file (default: 10000)'
    )

    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from existing progress'
    )

    return parser.parse_args()


def get_existing_media_ids(output_dir: Path) -> set:
    """Load existing media_ids from previous runs for resume mode."""
    existing_ids = set()

    # Look for existing shard files
    for parquet_file in output_dir.glob('hashes_*.parquet'):
        try:
            df = pd.read_parquet(parquet_file, columns=['media_id'])
            existing_ids.update(df['media_id'].tolist())
        except Exception as e:
            logger.warning(f"Could not read {parquet_file}: {e}")

    # Also check index file
    index_path = output_dir / 'index.parquet'
    if index_path.exists():
        try:
            df = pd.read_parquet(index_path, columns=['media_id'])
            existing_ids.update(df['media_id'].tolist())
        except Exception as e:
            logger.warning(f"Could not read index file: {e}")

    return existing_ids


def save_shard(records: list, output_dir: Path, shard_id: int) -> None:
    """Save a shard of hash records to parquet."""
    df = pd.DataFrame(records)
    shard_path = output_dir / f'hashes_{shard_id:04d}.parquet'
    df.to_parquet(shard_path, index=False)
    logger.info(f"Saved shard {shard_id} with {len(records)} records")


def save_index(all_records: list, output_dir: Path) -> None:
    """Save index file for fast lookups."""
    index_records = [
        {
            'media_id': r['media_id'],
            'shard_id': r['shard_id'],
            'idx': r['idx']
        }
        for r in all_records
    ]
    index_df = pd.DataFrame(index_records)
    index_path = output_dir / 'index.parquet'
    index_df.to_parquet(index_path, index=False)
    logger.info(f"Saved index with {len(index_records)} records")


def main():
    args = parse_args()

    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        return 1

    # Create output directory (include algorithm for organization)
    output_dir = Path(args.output_dir) / args.algorithm
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize hasher
    hasher = CryptoHasher(algorithm=args.algorithm)
    logger.info(f"Using {hasher}")

    # Read input data
    logger.info(f"Reading input from {args.input}")
    try:
        df = read_scraper_data(args.input)
    except Exception as e:
        logger.error(f"Failed to read input data: {e}")
        return 1

    logger.info(f"Loaded {len(df)} records")

    # Generate media_ids
    df['media_id'] = df['image_path'].apply(hash_image_path)

    # Handle resume mode
    existing_media_ids = set()
    if args.resume:
        existing_media_ids = get_existing_media_ids(output_dir)
        if existing_media_ids:
            logger.info(f"Resume mode: found {len(existing_media_ids)} existing records")
            df = df[~df['media_id'].isin(existing_media_ids)]
            logger.info(f"Remaining records to process: {len(df)}")

    if len(df) == 0:
        logger.info("No new records to process")
        return 0

    # Validate image paths
    logger.info("Validating image paths...")
    valid_mask = df['image_path'].apply(validate_image)
    df_valid = df[valid_mask].copy()
    invalid_count = len(df) - len(df_valid)
    if invalid_count > 0:
        logger.warning(f"Skipping {invalid_count} invalid images")
    logger.info(f"Valid images to process: {len(df_valid)}")

    if len(df_valid) == 0:
        logger.info("No valid images to process")
        return 0

    # Process in batches
    all_records = []
    current_shard_records = []
    shard_id = 0

    # Calculate starting shard_id if resuming
    if args.resume:
        existing_shards = list(output_dir.glob('hashes_*.parquet'))
        if existing_shards:
            shard_id = max(
                int(p.stem.split('_')[1]) for p in existing_shards
            ) + 1

    with tqdm(total=len(df_valid), desc=f"Hashing ({args.algorithm})") as pbar:
        for batch_start in range(0, len(df_valid), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(df_valid))
            batch_df = df_valid.iloc[batch_start:batch_end]

            # Get image paths
            image_paths = batch_df['image_path'].tolist()

            try:
                # Compute hashes
                hashes, valid_indices = hasher.hash_images(
                    image_paths, skip_invalid=True
                )

                # Build records for valid images
                for i, hash_hex in enumerate(hashes):
                    orig_idx = valid_indices[i]
                    row = batch_df.iloc[orig_idx]

                    record = {
                        'media_id': row['media_id'],
                        'user_id': str(row['user_id']),
                        'post_id': str(row['post_id']),
                        'timestamp_utc': str(row['timestamp_utc']),
                        'image_path': str(row['image_path']),
                        'hash': hash_hex,
                        'algorithm': args.algorithm,
                        'shard_id': shard_id,
                        'idx': len(current_shard_records)
                    }

                    current_shard_records.append(record)
                    all_records.append(record)

                    # Save shard if full
                    if len(current_shard_records) >= args.shard_size:
                        save_shard(current_shard_records, output_dir, shard_id)
                        shard_id += 1
                        current_shard_records = []

                pbar.update(len(batch_df))

            except Exception as e:
                logger.error(f"Error processing batch: {e}")
                pbar.update(len(batch_df))
                continue

    # Save remaining records
    if current_shard_records:
        save_shard(current_shard_records, output_dir, shard_id)

    # Save index
    save_index(all_records, output_dir)

    # Print statistics
    logger.info("=" * 60)
    logger.info("Layer 1 Complete!")
    logger.info(f"Total images hashed: {len(all_records)}")
    logger.info(f"Algorithm: {args.algorithm.upper()}")
    logger.info(f"Hash size: {hasher.hash_bits} bits ({hasher.hash_hex_length} hex chars)")
    logger.info(f"Output saved to {output_dir}")
    logger.info("=" * 60)

    return 0


if __name__ == '__main__':
    sys.exit(main())
