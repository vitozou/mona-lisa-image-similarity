"""
Unified Pipeline Runner for Coordination Detection

Runs image similarity pipelines with YAML configuration.
Supports both simple practitioner usage and research ablations.

Usage:
    # Simple usage (practitioner)
    python -m pipelines.runner --input input_data/

    # With custom config
    python -m pipelines.runner --config pipelines/config/default.yaml

    # Run specific experiment
    python -m pipelines.runner --config pipelines/config/experiments.yaml --experiment direct_pairwise_clip

    # Run experiment group
    python -m pipelines.runner --config pipelines/config/experiments.yaml --group all_pipelines

    # Run all experiments
    python -m pipelines.runner --config pipelines/config/experiments.yaml --all
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_command(cmd: List[str], description: str = "") -> int:
    """Run a shell command and return exit code."""
    logger.info(f"Running: {' '.join(cmd)}")
    if description:
        logger.info(f"  → {description}")

    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


class PipelineRunner:
    """Runs coordination detection pipelines."""

    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_exact_hash(self, settings: Dict[str, Any]) -> int:
        """Run EXACT_HASH pipeline."""
        logger.info("=" * 60)
        logger.info("Running EXACT_HASH Pipeline")
        logger.info("=" * 60)

        algorithm = settings.get('algorithm', 'md5')
        time_window = settings.get('time_window', 48)
        min_copies = settings.get('min_copies', 2)
        min_match_count = settings.get('min_match_count', 2)

        # Find input metadata file
        input_file = self._find_input_file()
        if not input_file:
            return 1

        # Layer 1: Hashing
        hashes_dir = self.output_dir / 'hashes' / algorithm
        cmd = [
            sys.executable, '-m', 'EXACT_HASH.hashing.cli',
            '--input', str(input_file),
            '--output-dir', str(self.output_dir / 'hashes'),
            '--algorithm', algorithm
        ]
        if run_command(cmd, "Layer 1: Computing cryptographic hashes") != 0:
            logger.error("Layer 1 failed")
            return 1

        # Layer 2: Matching
        cmd = [
            sys.executable, '-m', 'EXACT_HASH.matching.cli',
            '--hashes-dir', str(hashes_dir),
            '--output-dir', str(self.output_dir / 'matching'),
            '--time-window', str(time_window),
            '--min-copies', str(min_copies),
            '--min-match-count', str(min_match_count)
        ]
        if run_command(cmd, "Layer 2: Finding exact matches") != 0:
            logger.error("Layer 2 failed")
            return 1

        # Copy final output
        self._copy_final_output('matching/user_pairs.parquet')
        return 0

    def run_perceptual_hash(self, settings: Dict[str, Any]) -> int:
        """Run PERCEPTUAL_HASH pipeline."""
        logger.info("=" * 60)
        logger.info("Running PERCEPTUAL_HASH Pipeline")
        logger.info("=" * 60)

        algorithm = settings.get('algorithm', 'phash')
        hash_size = settings.get('hash_size', 8)
        threshold = settings.get('threshold', 10)
        time_window = settings.get('time_window', 48)
        min_match_count = settings.get('min_match_count', 2)

        input_file = self._find_input_file()
        if not input_file:
            return 1

        # Layer 1: Perceptual Hashing
        hashes_dir = self.output_dir / 'hashes' / algorithm
        cmd = [
            sys.executable, '-m', 'PERCEPTUAL_HASH.cli',
            '--input', str(input_file),
            '--output-dir', str(self.output_dir / 'hashes'),
            '--algorithm', algorithm,
            '--hash-size', str(hash_size)
        ]
        if run_command(cmd, "Layer 1: Computing perceptual hashes") != 0:
            logger.error("Layer 1 failed")
            return 1

        # Layer 2: Matching
        cmd = [
            sys.executable, '-m', 'PERCEPTUAL_HASH.matching.cli',
            '--hashes-dir', str(hashes_dir),
            '--output-dir', str(self.output_dir / 'matching'),
            '--max-distance', str(threshold),
            '--window-hours', str(time_window),
            '--min-match-count', str(min_match_count)
        ]
        if run_command(cmd, "Layer 2: Finding perceptually similar pairs") != 0:
            logger.error("Layer 2 failed")
            return 1

        self._copy_final_output('matching/user_pairs.parquet')
        return 0

    def run_direct_pairwise(self, settings: Dict[str, Any]) -> int:
        """Run DIRECT_PAIRWISE pipeline."""
        logger.info("=" * 60)
        logger.info("Running DIRECT_PAIRWISE Pipeline")
        logger.info("=" * 60)

        encoder = settings.get('encoder', 'clip')
        batch_size = settings.get('batch_size', 32)
        device = settings.get('device')
        threshold = settings.get('threshold', 0.85)
        top_k = settings.get('top_k', 50)
        min_match_count = settings.get('min_match_count', 2)

        input_file = self._find_input_file()
        if not input_file:
            return 1

        # Layer 1: Embeddings
        # Note: The CLI automatically appends encoder name to output-dir
        embeddings_base_dir = self.output_dir / 'embeddings'
        cmd = [
            sys.executable, '-m', 'DIRECT_PAIRWISE.embeddings.cli',
            '--input', str(input_file),
            '--output-dir', str(embeddings_base_dir),
            '--encoder', encoder,
            '--batch-size', str(batch_size)
        ]
        if device:
            cmd.extend(['--device', device])
        if run_command(cmd, "Layer 1: Generating image embeddings") != 0:
            logger.error("Layer 1 failed")
            return 1

        # The CLI saves embeddings to embeddings_base_dir/encoder
        embeddings_dir = embeddings_base_dir / encoder

        # Layer 2: Similarity Search
        similarity_dir = self.output_dir / 'similarity'
        cmd = [
            sys.executable, '-m', 'DIRECT_PAIRWISE.similarity_search.cli',
            '--embeddings-dir', str(embeddings_dir),
            '--output-dir', str(similarity_dir),
            '--threshold', str(threshold),
            '--top-k', str(top_k)
        ]
        if run_command(cmd, "Layer 2: Finding similar image pairs") != 0:
            logger.error("Layer 2 failed")
            return 1

        # Layer 3: Pair Extraction
        cmd = [
            sys.executable, '-m', 'DIRECT_PAIRWISE.pair_extraction.cli',
            '--image-pairs', str(similarity_dir / 'image_pairs.parquet'),
            '--output-dir', str(self.output_dir),
            '--min-match-count', str(min_match_count)
        ]
        if run_command(cmd, "Layer 3: Aggregating to user pairs") != 0:
            logger.error("Layer 3 failed")
            return 1

        return 0

    def run_image_centric_clustering(self, settings: Dict[str, Any]) -> int:
        """Run IMAGE_CENTRIC_CLUSTERING pipeline."""
        logger.info("=" * 60)
        logger.info("Running IMAGE_CENTRIC_CLUSTERING Pipeline")
        logger.info("=" * 60)

        encoder = settings.get('encoder', 'clip')
        batch_size = settings.get('batch_size', 32)
        device = settings.get('device')
        min_cluster_size = settings.get('min_cluster_size', 5)
        min_samples = settings.get('min_samples', 3)
        cluster_selection_epsilon = settings.get('cluster_selection_epsilon', 0.1)
        min_shared_clusters = settings.get('min_shared_clusters', 2)

        input_file = self._find_input_file()
        if not input_file:
            return 1

        # Layer 1: Embeddings
        # Note: The CLI automatically appends encoder name to output-dir
        embeddings_base_dir = self.output_dir / 'embeddings'
        cmd = [
            sys.executable, '-m', 'IMAGE-CENTRIC_CLUSTERING.embeddings.cli',
            '--input', str(input_file),
            '--output-dir', str(embeddings_base_dir),
            '--encoder', encoder,
            '--batch-size', str(batch_size)
        ]
        if device:
            cmd.extend(['--device', device])
        if run_command(cmd, "Layer 1: Generating image embeddings") != 0:
            logger.error("Layer 1 failed")
            return 1

        # The CLI saves embeddings to embeddings_base_dir/encoder
        embeddings_dir = embeddings_base_dir / encoder

        # Layer 2: Clustering
        clusters_dir = self.output_dir / 'clusters'
        cmd = [
            sys.executable, '-m', 'IMAGE-CENTRIC_CLUSTERING.clustering.cli',
            '--embeddings-dir', str(embeddings_dir),
            '--output-dir', str(clusters_dir),
            '--algorithm', 'hdbscan',
            '--min-cluster-size', str(min_cluster_size),
            '--min-samples', str(min_samples)
        ]
        if run_command(cmd, "Layer 2: Clustering images") != 0:
            logger.error("Layer 2 failed")
            return 1

        # Layer 2.5: Super Embeddings (cluster centroids + similarity)
        super_emb_dir = self.output_dir / 'super_embeddings'
        similarity_threshold = settings.get('super_embedding_threshold', 0.7)
        cmd = [
            sys.executable, '-m', 'pipelines.super_embedding.cli',
            '--embeddings-dir', str(embeddings_dir),
            '--clusters', str(clusters_dir / 'image_clusters.parquet'),
            '--cluster-type', 'image',
            '--output-dir', str(super_emb_dir),
            '--similarity-threshold', str(similarity_threshold),
            '--normalize'
        ]
        if run_command(cmd, "Layer 2.5: Computing super embeddings (cluster centroids)") != 0:
            logger.warning("Layer 2.5 failed (non-critical, continuing)")
            # Non-critical layer, continue with pipeline

        # Layer 3: User Mapping
        user_mapping_dir = self.output_dir / 'user_mapping'
        cmd = [
            sys.executable, '-m', 'IMAGE-CENTRIC_CLUSTERING.user_mapping.cli',
            '--clusters', str(clusters_dir / 'image_clusters.parquet'),
            '--metadata', str(embeddings_dir),
            '--output-dir', str(user_mapping_dir)
        ]
        if run_command(cmd, "Layer 3: Mapping clusters to users") != 0:
            logger.error("Layer 3 failed")
            return 1

        # Layer 4: Coordination Detection
        cmd = [
            sys.executable, '-m', 'IMAGE-CENTRIC_CLUSTERING.coordination.cli',
            '--user-clusters', str(user_mapping_dir / 'user_clusters.json'),
            '--output-dir', str(self.output_dir),
            '--min-shared-clusters', str(min_shared_clusters)
        ]
        if run_command(cmd, "Layer 4: Detecting coordinated users") != 0:
            logger.error("Layer 4 failed")
            return 1

        return 0

    def _find_input_file(self) -> Optional[Path]:
        """Find the input metadata file."""
        # Check for common input file names
        for name in ['metadata.parquet', 'metadata.csv', 'data.parquet', 'data.csv']:
            path = self.input_dir / name
            if path.exists():
                logger.info(f"Using input file: {path}")
                return path

        # Check for any parquet/csv file
        parquet_files = list(self.input_dir.glob('*.parquet'))
        if parquet_files:
            logger.info(f"Using input file: {parquet_files[0]}")
            return parquet_files[0]

        csv_files = list(self.input_dir.glob('*.csv'))
        if csv_files:
            logger.info(f"Using input file: {csv_files[0]}")
            return csv_files[0]

        logger.error(f"No input file found in {self.input_dir}")
        logger.error("Expected: metadata.parquet, metadata.csv, or any .parquet/.csv file")
        return None

    def _copy_final_output(self, relative_path: str) -> None:
        """Copy intermediate output to final location."""
        src = self.output_dir / relative_path
        if src.exists():
            import shutil
            dst = self.output_dir / 'user_pairs.parquet'
            shutil.copy(src, dst)
            logger.info(f"Final output: {dst}")


def run_experiment(
    config: Dict[str, Any],
    experiment_name: str,
    viz_formats: List[str] = None
) -> int:
    """Run a single experiment from config."""
    experiments = config.get('experiments', {})

    if experiment_name not in experiments:
        logger.error(f"Experiment '{experiment_name}' not found in config")
        logger.info(f"Available experiments: {list(experiments.keys())}")
        return 1

    exp = experiments[experiment_name]
    pipeline = exp.get('pipeline')
    output_dir = exp.get('output_dir', f"output/experiments/{experiment_name}/")
    settings = exp.get('settings', {})

    logger.info(f"\n{'='*60}")
    logger.info(f"EXPERIMENT: {exp.get('name', experiment_name)}")
    logger.info(f"Description: {exp.get('description', 'N/A')}")
    logger.info(f"Pipeline: {pipeline}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"{'='*60}\n")

    input_dir = config.get('input_dir', 'input_data/')
    runner = PipelineRunner(input_dir, output_dir)

    start_time = time.time()

    # Map pipeline names to methods
    pipeline_methods = {
        'exact_hash': runner.run_exact_hash,
        'perceptual_hash': runner.run_perceptual_hash,
        'direct_pairwise': runner.run_direct_pairwise,
        'image_centric_clustering': runner.run_image_centric_clustering,
    }

    if pipeline not in pipeline_methods:
        logger.error(f"Unknown pipeline: {pipeline}")
        logger.info(f"Available pipelines: {list(pipeline_methods.keys())}")
        return 1

    result = pipeline_methods[pipeline](settings)

    # Generate visualizations after successful pipeline run
    if result == 0:
        generate_visualizations(
            output_dir=Path(output_dir),
            input_dir=Path(input_dir),
            formats=viz_formats
        )

    elapsed = time.time() - start_time
    logger.info(f"\nExperiment completed in {elapsed:.1f}s with exit code {result}")

    return result


def run_group(
    config: Dict[str, Any],
    group_name: str,
    viz_formats: List[str] = None
) -> Dict[str, int]:
    """Run a group of experiments."""
    groups = config.get('groups', {})

    if group_name not in groups:
        logger.error(f"Group '{group_name}' not found in config")
        logger.info(f"Available groups: {list(groups.keys())}")
        return {}

    group = groups[group_name]
    experiments = group.get('experiments', [])

    logger.info(f"\n{'#'*60}")
    logger.info(f"RUNNING GROUP: {group_name}")
    logger.info(f"Description: {group.get('description', 'N/A')}")
    logger.info(f"Experiments: {len(experiments)}")
    logger.info(f"{'#'*60}\n")

    results = {}
    for exp_name in experiments:
        results[exp_name] = run_experiment(config, exp_name, viz_formats)

    # Summary
    logger.info(f"\n{'#'*60}")
    logger.info("GROUP SUMMARY")
    logger.info(f"{'#'*60}")
    for exp_name, code in results.items():
        status = "PASSED" if code == 0 else "FAILED"
        logger.info(f"  {exp_name}: {status}")

    return results


def run_simple(
    input_dir: str,
    output_dir: str,
    pipeline: str,
    settings: Dict[str, Any],
    viz_formats: List[str] = None
) -> int:
    """Run a simple pipeline without experiments config."""
    runner = PipelineRunner(input_dir, output_dir)

    pipeline_methods = {
        'exact_hash': runner.run_exact_hash,
        'perceptual_hash': runner.run_perceptual_hash,
        'direct_pairwise': runner.run_direct_pairwise,
        'image_centric_clustering': runner.run_image_centric_clustering,
    }

    if pipeline not in pipeline_methods:
        logger.error(f"Unknown pipeline: {pipeline}")
        return 1

    result = pipeline_methods[pipeline](settings)

    # Generate visualizations after successful pipeline run
    if result == 0:
        generate_visualizations(
            output_dir=Path(output_dir),
            input_dir=Path(input_dir),
            formats=viz_formats
        )

    return result


def generate_visualizations(
    output_dir: Path,
    input_dir: Optional[Path] = None,
    formats: List[str] = None
) -> None:
    """
    Generate visualizations for pipeline output.

    Args:
        output_dir: Pipeline output directory
        input_dir: Input directory (for image pair visualization)
        formats: Output formats (default: ['html', 'png'])
    """
    try:
        from pipelines.viz import VizGenerator, VizConfig

        config = VizConfig(formats=formats or ['html', 'png'])

        # Use input_dir for image base directory
        image_base_dir = input_dir if input_dir else None

        generator = VizGenerator(
            output_dir=output_dir,
            config=config,
            image_base_dir=image_base_dir
        )

        logger.info("Generating visualizations...")
        outputs = generator.generate_all()

        if outputs:
            logger.info(f"Visualizations saved to {output_dir / 'viz'}")
    except ImportError as e:
        logger.warning(f"Visualization module not available: {e}")
        logger.warning("Install visualization dependencies: pip install matplotlib plotly pyvis networkx")
    except Exception as e:
        logger.warning(f"Visualization generation failed: {e}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run coordination detection pipelines.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Simple usage (uses default config)
    python -m pipelines.runner --input input_data/

    # Custom config
    python -m pipelines.runner --config pipelines/config/default.yaml

    # Run specific experiment
    python -m pipelines.runner --config pipelines/config/experiments.yaml --experiment exact_hash

    # Run experiment group
    python -m pipelines.runner --config pipelines/config/experiments.yaml --group all_pipelines

    # Run all experiments
    python -m pipelines.runner --config pipelines/config/experiments.yaml --all

    # List available experiments/groups
    python -m pipelines.runner --config pipelines/config/experiments.yaml --list
        """
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='pipelines/config/default.yaml',
        help='Path to YAML configuration file'
    )

    parser.add_argument(
        '--input', '-i',
        type=str,
        help='Input directory (overrides config)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output directory (overrides config)'
    )

    parser.add_argument(
        '--experiment', '-e',
        type=str,
        help='Run specific experiment by name'
    )

    parser.add_argument(
        '--group', '-g',
        type=str,
        help='Run experiment group by name'
    )

    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help='Run all experiments'
    )

    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List available experiments and groups'
    )

    # Visualization options
    parser.add_argument(
        '--viz-formats',
        nargs='+',
        default=['html', 'png'],
        choices=['html', 'png', 'pdf'],
        help='Output formats for visualizations (default: html png)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    config = load_config(config_path)

    # Override with CLI args
    if args.input:
        config['input_dir'] = args.input
    if args.output:
        config['output_dir'] = args.output

    # List mode
    if args.list:
        print("\nAvailable Experiments:")
        print("-" * 40)
        for name, exp in config.get('experiments', {}).items():
            print(f"  {name}")
            print(f"    → {exp.get('description', 'No description')}")

        print("\nAvailable Groups:")
        print("-" * 40)
        for name, group in config.get('groups', {}).items():
            exps = group.get('experiments', [])
            print(f"  {name} ({len(exps)} experiments)")
            print(f"    → {group.get('description', 'No description')}")
        return 0

    # Run all experiments
    if args.all:
        results = {}
        for exp_name in config.get('experiments', {}).keys():
            results[exp_name] = run_experiment(
                config, exp_name, args.viz_formats
            )

        # Summary
        logger.info(f"\n{'='*60}")
        logger.info("ALL EXPERIMENTS SUMMARY")
        logger.info(f"{'='*60}")
        passed = sum(1 for r in results.values() if r == 0)
        failed = sum(1 for r in results.values() if r != 0)
        logger.info(f"Passed: {passed}, Failed: {failed}")
        for exp_name, code in results.items():
            status = "PASSED" if code == 0 else "FAILED"
            logger.info(f"  {exp_name}: {status}")

        return 0 if failed == 0 else 1

    # Run experiment group
    if args.group:
        results = run_group(config, args.group, args.viz_formats)
        failed = sum(1 for r in results.values() if r != 0)
        return 0 if failed == 0 else 1

    # Run specific experiment
    if args.experiment:
        return run_experiment(config, args.experiment, args.viz_formats)

    # Simple run using pipeline from config
    pipeline = config.get('pipeline', 'direct_pairwise')
    settings = config.get('settings', {})
    input_dir = config.get('input_dir', 'input_data/')
    output_dir = config.get('output_dir', 'output/')

    logger.info("Running single pipeline from config")
    return run_simple(
        input_dir, output_dir, pipeline, settings,
        args.viz_formats
    )


if __name__ == '__main__':
    sys.exit(main())
