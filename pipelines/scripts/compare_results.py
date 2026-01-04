"""
Compare Results Across Experiments

Analyzes and compares user pairs detected by different pipeline experiments.
Generates summary statistics and overlap analysis.

Usage:
    python -m pipelines.scripts.compare_results --output-dir output/experiments/
    python -m pipelines.scripts.compare_results --experiments exact_hash direct_pairwise_clip
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_user_pairs(experiment_dir: Path) -> pd.DataFrame:
    """Load user pairs from an experiment directory."""
    # Check common output locations
    for path in [
        experiment_dir / 'user_pairs.parquet',
        experiment_dir / 'matching' / 'user_pairs.parquet',
        experiment_dir / 'coordination' / 'user_pairs.parquet',
    ]:
        if path.exists():
            return pd.read_parquet(path)

    raise FileNotFoundError(f"No user_pairs.parquet found in {experiment_dir}")


def get_user_pair_set(df: pd.DataFrame) -> Set[Tuple[str, str]]:
    """Convert DataFrame to set of (user_a, user_b) tuples."""
    pairs = set()
    for _, row in df.iterrows():
        # Canonical ordering
        pair = tuple(sorted([str(row['user_a']), str(row['user_b'])]))
        pairs.add(pair)
    return pairs


def compute_overlap(set_a: Set, set_b: Set) -> Dict[str, float]:
    """Compute overlap statistics between two sets."""
    if not set_a and not set_b:
        return {'jaccard': 0.0, 'overlap_a': 0.0, 'overlap_b': 0.0}

    intersection = set_a & set_b
    union = set_a | set_b

    return {
        'intersection': len(intersection),
        'union': len(union),
        'jaccard': len(intersection) / len(union) if union else 0.0,
        'overlap_a': len(intersection) / len(set_a) if set_a else 0.0,
        'overlap_b': len(intersection) / len(set_b) if set_b else 0.0,
    }


def compare_experiments(experiments_dir: Path, experiment_names: List[str] = None) -> Dict:
    """Compare results across experiments."""
    # Find all experiment directories
    if experiment_names:
        exp_dirs = {name: experiments_dir / name for name in experiment_names}
    else:
        exp_dirs = {d.name: d for d in experiments_dir.iterdir() if d.is_dir()}

    # Load results
    results = {}
    pair_sets = {}

    for name, path in exp_dirs.items():
        try:
            df = load_user_pairs(path)
            results[name] = {
                'path': str(path),
                'user_pairs': len(df),
                'unique_users': len(set(df['user_a'].tolist() + df['user_b'].tolist())),
                'avg_match_count': float(df['match_count'].mean()) if len(df) > 0 else 0,
                'max_match_count': int(df['match_count'].max()) if len(df) > 0 else 0,
                'avg_similarity': float(df['avg_similarity'].mean()) if 'avg_similarity' in df.columns and len(df) > 0 else None,
            }
            pair_sets[name] = get_user_pair_set(df)
            logger.info(f"Loaded {name}: {len(df)} user pairs")
        except FileNotFoundError as e:
            logger.warning(f"Skipping {name}: {e}")
            continue
        except Exception as e:
            logger.warning(f"Error loading {name}: {e}")
            continue

    if not results:
        logger.error("No experiment results found")
        return {}

    # Compute pairwise overlaps
    overlaps = {}
    exp_names = list(pair_sets.keys())
    for i, name_a in enumerate(exp_names):
        for name_b in exp_names[i + 1:]:
            key = f"{name_a}_vs_{name_b}"
            overlaps[key] = compute_overlap(pair_sets[name_a], pair_sets[name_b])

    # Find consensus pairs (detected by all experiments)
    if len(pair_sets) > 1:
        consensus = set.intersection(*pair_sets.values())
    else:
        consensus = list(pair_sets.values())[0] if pair_sets else set()

    # Find unique pairs (only detected by one experiment)
    unique_to = {}
    for name, pairs in pair_sets.items():
        other_pairs = set.union(*[p for n, p in pair_sets.items() if n != name]) if len(pair_sets) > 1 else set()
        unique_to[name] = len(pairs - other_pairs)

    return {
        'experiments': results,
        'overlaps': overlaps,
        'consensus_pairs': len(consensus),
        'unique_to_experiment': unique_to,
        'total_unique_pairs': len(set.union(*pair_sets.values()) if pair_sets else set()),
    }


def print_comparison_report(comparison: Dict) -> None:
    """Print a formatted comparison report."""
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPARISON REPORT")
    print("=" * 70)

    # Per-experiment stats
    print("\n--- Per-Experiment Statistics ---\n")
    print(f"{'Experiment':<30} {'Pairs':>8} {'Users':>8} {'Avg Match':>10} {'Avg Sim':>10}")
    print("-" * 70)

    for name, stats in comparison.get('experiments', {}).items():
        avg_sim = f"{stats['avg_similarity']:.3f}" if stats['avg_similarity'] else "N/A"
        print(f"{name:<30} {stats['user_pairs']:>8} {stats['unique_users']:>8} "
              f"{stats['avg_match_count']:>10.1f} {avg_sim:>10}")

    # Overlap analysis
    if comparison.get('overlaps'):
        print("\n--- Pairwise Overlap Analysis ---\n")
        print(f"{'Comparison':<40} {'Jaccard':>10} {'Shared':>10}")
        print("-" * 60)

        for key, overlap in comparison['overlaps'].items():
            print(f"{key:<40} {overlap['jaccard']:>10.3f} {overlap['intersection']:>10}")

    # Summary
    print("\n--- Summary ---\n")
    print(f"Total unique user pairs (union): {comparison.get('total_unique_pairs', 0)}")
    print(f"Consensus pairs (all experiments): {comparison.get('consensus_pairs', 0)}")

    if comparison.get('unique_to_experiment'):
        print("\nPairs unique to each experiment:")
        for name, count in comparison['unique_to_experiment'].items():
            print(f"  {name}: {count}")

    print("\n" + "=" * 70)


def save_comparison(comparison: Dict, output_path: Path) -> None:
    """Save comparison results to JSON."""
    with open(output_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Saved comparison to {output_path}")


def generate_combined_output(experiments_dir: Path, pair_sets: Dict[str, Set], output_path: Path) -> None:
    """Generate combined user pairs with source experiments."""
    records = []

    # Track which experiments found each pair
    pair_sources = defaultdict(list)
    for exp_name, pairs in pair_sets.items():
        for pair in pairs:
            pair_sources[pair].append(exp_name)

    for pair, sources in pair_sources.items():
        records.append({
            'user_a': pair[0],
            'user_b': pair[1],
            'detected_by': sources,
            'num_detections': len(sources),
        })

    df = pd.DataFrame(records)
    df = df.sort_values('num_detections', ascending=False)
    df.to_parquet(output_path, index=False)
    logger.info(f"Saved combined pairs to {output_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Compare results across pipeline experiments.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Compare all experiments
    python -m pipelines.scripts.compare_results --output-dir output/experiments/

    # Compare specific experiments
    python -m pipelines.scripts.compare_results \\
        --output-dir output/experiments/ \\
        --experiments exact_hash direct_pairwise_clip clustering_clip

    # Save comparison report
    python -m pipelines.scripts.compare_results \\
        --output-dir output/experiments/ \\
        --save-report comparison_report.json
        """
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/experiments/',
        help='Directory containing experiment outputs'
    )

    parser.add_argument(
        '--experiments', '-e',
        nargs='+',
        help='Specific experiments to compare (default: all)'
    )

    parser.add_argument(
        '--save-report',
        type=str,
        help='Save comparison report to JSON file'
    )

    parser.add_argument(
        '--save-combined',
        type=str,
        help='Save combined user pairs with detection sources'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    experiments_dir = Path(args.output_dir)
    if not experiments_dir.exists():
        logger.error(f"Output directory not found: {experiments_dir}")
        return 1

    # Run comparison
    comparison = compare_experiments(experiments_dir, args.experiments)

    if not comparison:
        return 1

    # Print report
    print_comparison_report(comparison)

    # Save report if requested
    if args.save_report:
        save_comparison(comparison, Path(args.save_report))

    # Generate combined output if requested
    if args.save_combined:
        # Reload pair sets for combined output
        pair_sets = {}
        for name in comparison['experiments'].keys():
            try:
                df = load_user_pairs(experiments_dir / name)
                pair_sets[name] = get_user_pair_set(df)
            except Exception:
                continue
        generate_combined_output(experiments_dir, pair_sets, Path(args.save_combined))

    return 0


if __name__ == '__main__':
    sys.exit(main())
