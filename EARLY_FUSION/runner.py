"""
M1 Early Fusion Pipeline Runner

Main entry point for running the complete M1 Early Fusion pipeline:
1. Generate image embeddings (CLIP)
2. Generate text embeddings (BERTweet + OCR)
3. Fuse embeddings (concatenate + PCA)
4. Similarity search (FAISS)
5. Graph construction
6. Clustering (Leiden)
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional
import yaml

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
    Run the complete M1 Early Fusion pipeline.

    Args:
        input_path: Path to input metadata file (CSV or Parquet)
        output_dir: Output directory
        config: Configuration dictionary
        skip_existing: Whether to skip steps with existing output
    """
    import pandas as pd
    import numpy as np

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
            # Try to import CO-IMAGE encoder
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
        from M1_EARLY_FUSION.embeddings.text.encoder import BERTweetEncoder
        from M1_EARLY_FUSION.embeddings.text.preprocessor import TweetPreprocessor
        from M1_EARLY_FUSION.embeddings.text.shard_manager import TextShardManager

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
                from M1_EARLY_FUSION.embeddings.text.ocr_extractor import MemeOCRExtractor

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

    # =========================================================================
    # STEP 3: Fuse Embeddings
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEP 3: Fusing embeddings...")
    logger.info("=" * 60)

    fused_dir = output_path / 'embeddings' / 'fused'
    fused_emb_file = fused_dir / 'fused_embeddings.npy'

    if skip_existing and fused_emb_file.exists():
        logger.info("Fused embeddings already exist, skipping...")
    else:
        from M1_EARLY_FUSION.fusion.concatenator import EarlyFusionConcatenator
        from M1_EARLY_FUSION.fusion.pca_reducer import PCAReducer
        from M1_EARLY_FUSION.fusion.missing_handler import MissingModalityHandler

        # Load image embeddings
        image_embeddings_list = []
        image_metadata_list = []
        for emb_file in sorted(image_emb_dir.glob("embeddings_*.npy")):
            image_embeddings_list.append(np.load(emb_file))
            shard_id = emb_file.stem.split('_')[1]
            meta_file = image_emb_dir / f"metadata_{shard_id}.parquet"
            if meta_file.exists():
                image_metadata_list.append(pd.read_parquet(meta_file))

        image_embeddings = np.vstack(image_embeddings_list)
        image_metadata = pd.concat(image_metadata_list, ignore_index=True)

        # Load text embeddings
        text_embeddings_list = []
        text_metadata_list = []
        for emb_file in sorted(text_emb_dir.glob("text_embeddings_*.npy")):
            text_embeddings_list.append(np.load(emb_file))
            shard_id = emb_file.stem.split('_')[-1]
            meta_file = text_emb_dir / f"text_metadata_{shard_id}.parquet"
            if meta_file.exists():
                text_metadata_list.append(pd.read_parquet(meta_file))

        text_embeddings = np.vstack(text_embeddings_list)
        text_metadata = pd.concat(text_metadata_list, ignore_index=True)

        # Align by post_id
        image_post_ids = image_metadata['post_id'].astype(str).tolist()
        text_id_to_idx = {pid: idx for idx, pid in enumerate(text_metadata['post_id'].astype(str))}

        aligned_image = []
        aligned_text = []
        aligned_meta = []
        missing_mask = []

        for idx, post_id in enumerate(image_post_ids):
            if post_id in text_id_to_idx:
                text_idx = text_id_to_idx[post_id]
                aligned_image.append(image_embeddings[idx])
                aligned_text.append(text_embeddings[text_idx])
                aligned_meta.append(image_metadata.iloc[idx].to_dict())
                missing_mask.append(np.allclose(text_embeddings[text_idx], 0))

        aligned_image = np.array(aligned_image)
        aligned_text = np.array(aligned_text)
        missing_mask = np.array(missing_mask)

        logger.info(f"Aligned {len(aligned_image)} embeddings, {missing_mask.sum()} with missing text")

        # Missing modality handler
        fusion_config = config['fusion']
        missing_config = fusion_config.get('missing_modality', {})
        missing_handler = MissingModalityHandler(
            strategy=missing_config.get('strategy', 'zero')
        )

        img_emb, txt_emb, valid_indices, meta = missing_handler.apply_strategy(
            aligned_image, aligned_text, missing_mask, aligned_meta
        )

        # Concatenate
        concatenator = EarlyFusionConcatenator(
            image_dim=fusion_config.get('image_dim', 768),
            text_dim=fusion_config.get('text_dim', 768),
            normalize_modalities=fusion_config.get('normalize_modalities', True),
            normalize_fused=fusion_config.get('normalize_fused', True)
        )

        fused_emb = concatenator.fuse(img_emb, txt_emb)
        logger.info(f"Fused embeddings shape: {fused_emb.shape}")

        # Optional PCA
        pca_config = fusion_config.get('pca', {})
        if pca_config.get('enabled', False):
            pca = PCAReducer(
                input_dim=fused_emb.shape[1],
                output_dim=pca_config.get('output_dim', 768)
            )
            fused_emb = pca.fit_transform(fused_emb)
            logger.info(f"PCA reduced to {fused_emb.shape[1]} dimensions")

            fused_dir.mkdir(parents=True, exist_ok=True)
            pca.save(fused_dir / 'pca_model.joblib')

        # Save
        fused_dir.mkdir(parents=True, exist_ok=True)
        np.save(fused_emb_file, fused_emb)

        if meta is not None:
            meta_df = pd.DataFrame(meta)
        else:
            meta_df = pd.DataFrame(aligned_meta)
        if valid_indices is not None:
            meta_df = meta_df.iloc[valid_indices].reset_index(drop=True)
        meta_df.to_parquet(fused_dir / 'fused_metadata.parquet', index=False)

        logger.info(f"Saved {len(fused_emb)} fused embeddings")

    # =========================================================================
    # STEP 4-6: Similarity Search, Graph Construction, Clustering
    # =========================================================================
    logger.info("=" * 60)
    logger.info("STEPS 4-6: Similarity search, graph construction, clustering")
    logger.info("=" * 60)
    logger.info("These steps reuse CO-IMAGE components.")
    logger.info("Run the following commands to complete the pipeline:")
    logger.info("")
    logger.info(f"  # Similarity Search")
    logger.info(f"  python -m CO_IMAGE.similarity_search.FAISS_FlatIP.cli \\")
    logger.info(f"    --embeddings-dir {fused_dir}")
    logger.info("")
    logger.info(f"  # Graph Construction")
    logger.info(f"  python -m CO_IMAGE.graphs.cli \\")
    logger.info(f"    --pairs-dir {output_path / 'similarity'}")
    logger.info("")
    logger.info(f"  # Clustering")
    logger.info(f"  python -m CO_IMAGE.clustering.cli \\")
    logger.info(f"    --edges-dir {output_path / 'graphs'}")

    logger.info("=" * 60)
    logger.info("M1 Early Fusion embedding generation complete!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Run M1 Early Fusion pipeline'
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input metadata file (CSV or Parquet)'
    )

    parser.add_argument(
        '--output', '-o',
        default='output/M1_EARLY_FUSION',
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
