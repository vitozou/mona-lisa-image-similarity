"""
CLI script for clustering user similarity graph.

Takes Phase 4 user edges, applies pruning, and detects communities.
"""

import argparse
import logging
import sys
import json
from pathlib import Path
import pandas as pd

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from clustering.clusterer import Clusterer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Cluster user similarity graph from Phase 4 edges"
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to user_edges.parquet from Phase 4'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/clusters/',
        help='Output directory for cluster files (default: output/clusters/)'
    )
    
    parser.add_argument(
        '--edge-weight-threshold',
        type=float,
        default=None,
        help='Minimum edge weight to keep (optional)'
    )
    
    parser.add_argument(
        '--edge-match-count-threshold',
        type=int,
        default=None,
        help='Minimum match_count to keep (optional)'
    )
    
    parser.add_argument(
        '--pruning-method',
        type=str,
        choices=['none', 'degree', 'kcore'],
        default='kcore',
        help='Node pruning method: none, degree, or kcore (default: kcore)'
    )
    
    parser.add_argument(
        '--pruning-param',
        type=int,
        default=2,
        help='Parameter for pruning (k for k-core, min_degree for degree) (default: 2)'
    )
    
    parser.add_argument(
        '--clustering-algorithm',
        type=str,
        choices=['leiden', 'louvain'],
        default='leiden',
        help='Community detection algorithm: leiden or louvain (default: leiden)'
    )
    
    parser.add_argument(
        '--resolution',
        type=float,
        default=1.0,
        help='Resolution parameter for Leiden/Louvain (default: 1.0)'
    )
    
    parser.add_argument(
        '--min-cluster-size',
        type=int,
        default=3,
        help='Minimum cluster size to keep (default: 3)'
    )
    
    parser.add_argument(
        '--compute-centrality',
        action='store_true',
        help='Compute pagerank and betweenness centrality (slower)'
    )
    
    parser.add_argument(
        '--generate-reports',
        action='store_true',
        help='Generate JSON reports per cluster'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Reading user edges from: {args.input}")
    try:
        edges_df = pd.read_parquet(input_path)
    except Exception as e:
        logger.error(f"Failed to read input file: {e}")
        sys.exit(1)
    
    logger.info(f"Loaded {len(edges_df)} user edges")
    
    # Validate required columns
    required_columns = ['user_u', 'user_v']
    missing_columns = [col for col in required_columns if col not in edges_df.columns]
    
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        logger.error(f"Available columns: {list(edges_df.columns)}")
        sys.exit(1)
    
    # Check for weight column
    if 'weight' not in edges_df.columns:
        logger.warning("'weight' column not found, will use uniform weights")
        edges_df['weight'] = 1.0
    
    # Initialize clusterer
    clusterer = Clusterer(
        edge_weight_threshold=args.edge_weight_threshold,
        edge_match_count_threshold=args.edge_match_count_threshold,
        pruning_method=args.pruning_method,
        pruning_param=args.pruning_param,
        clustering_algorithm=args.clustering_algorithm,
        resolution=args.resolution,
        min_cluster_size=args.min_cluster_size,
        compute_centrality=args.compute_centrality
    )
    
    logger.info("Starting clustering pipeline...")
    logger.info(f"  Edge thresholding: weight>={args.edge_weight_threshold}, match_count>={args.edge_match_count_threshold}")
    logger.info(f"  Pruning: {args.pruning_method} (param={args.pruning_param})")
    logger.info(f"  Clustering: {args.clustering_algorithm} (resolution={args.resolution})")
    logger.info(f"  Min cluster size: {args.min_cluster_size}")
    
    # Run pipeline
    try:
        results = clusterer.run_pipeline(edges_df)
    except Exception as e:
        logger.error(f"Error during clustering: {e}", exc_info=True)
        sys.exit(1)
    
    # Write outputs
    clusters_df = results['clusters']
    cluster_summary_df = results['cluster_summary']
    cluster_edges_df = results['cluster_edges']
    
    # Write clusters.parquet
    clusters_path = output_dir / 'clusters.parquet'
    logger.info(f"Writing {len(clusters_df)} user assignments to: {clusters_path}")
    try:
        clusters_df.to_parquet(clusters_path, index=False)
        logger.info(f"Successfully wrote clusters to: {clusters_path}")
    except Exception as e:
        logger.error(f"Failed to write clusters: {e}")
        sys.exit(1)
    
    # Write cluster_summary.parquet
    if len(cluster_summary_df) > 0:
        summary_path = output_dir / 'cluster_summary.parquet'
        logger.info(f"Writing {len(cluster_summary_df)} cluster summaries to: {summary_path}")
        try:
            # Convert top_users_by_degree list to JSON string for parquet compatibility
            summary_to_write = cluster_summary_df.copy()
            if 'top_users_by_degree' in summary_to_write.columns:
                summary_to_write['top_users_by_degree'] = summary_to_write['top_users_by_degree'].apply(
                    lambda x: json.dumps(x) if isinstance(x, list) else json.dumps([])
                )
            summary_to_write.to_parquet(summary_path, index=False)
            logger.info(f"Successfully wrote cluster summary to: {summary_path}")
        except Exception as e:
            logger.error(f"Failed to write cluster summary: {e}")
            sys.exit(1)
    else:
        logger.warning("No clusters found, skipping cluster_summary.parquet")
    
    # Write cluster_edges.parquet
    if len(cluster_edges_df) > 0:
        edges_path = output_dir / 'cluster_edges.parquet'
        logger.info(f"Writing {len(cluster_edges_df)} cluster edges to: {edges_path}")
        try:
            cluster_edges_df.to_parquet(edges_path, index=False)
            logger.info(f"Successfully wrote cluster edges to: {edges_path}")
        except Exception as e:
            logger.error(f"Failed to write cluster edges: {e}")
            sys.exit(1)
    else:
        logger.warning("No cluster edges found, skipping cluster_edges.parquet")
    
    # Generate cluster reports if requested
    if args.generate_reports and len(cluster_summary_df) > 0:
        reports_dir = output_dir / 'cluster_reports'
        reports_dir.mkdir(exist_ok=True)
        
        logger.info(f"Generating cluster reports in: {reports_dir}")
        
        for _, cluster_row in cluster_summary_df.iterrows():
            cluster_id = cluster_row['cluster_id']
            
            # Get cluster members
            cluster_users = clusters_df[clusters_df['cluster_id'] == cluster_id]['user_id'].tolist()
            
            # Get cluster edges
            cluster_edges = cluster_edges_df[cluster_edges_df['cluster_id'] == cluster_id]
            
            # Create report
            report = {
                'cluster_id': int(cluster_id),
                'num_users': int(cluster_row['num_users']),
                'num_edges': int(cluster_row['num_edges']),
                'density': float(cluster_row['density']),
                'avg_edge_weight': float(cluster_row['avg_edge_weight']),
                'suspiciousness_score': float(cluster_row.get('suspiciousness_score', 0.0)),
                'users': cluster_users,
                'top_users_by_degree': cluster_row.get('top_users_by_degree', []),
                'edge_statistics': {
                    'total_match_count': int(cluster_row.get('total_match_count', 0)),
                    'avg_match_count': float(cluster_row.get('avg_match_count', 0.0)),
                    'avg_topm_mean': float(cluster_row.get('avg_topm_mean', 0.0)),
                    'avg_mean_sim': float(cluster_row.get('avg_mean_sim', 0.0))
                },
                'sample_edges': cluster_edges.head(10).to_dict('records') if len(cluster_edges) > 0 else []
            }
            
            # Write report
            report_path = reports_dir / f'cluster_{cluster_id}.json'
            try:
                with open(report_path, 'w') as f:
                    json.dump(report, f, indent=2, default=str)
            except Exception as e:
                logger.warning(f"Failed to write report for cluster {cluster_id}: {e}")
        
        logger.info(f"Generated {len(cluster_summary_df)} cluster reports")
    
    # Print statistics
    logger.info("\n" + "="*60)
    logger.info("Clustering Statistics:")
    logger.info("="*60)
    
    if len(clusters_df) > 0:
        clustered_users = len(clusters_df[clusters_df['cluster_id'] != -1])
        unclustered_users = len(clusters_df[clusters_df['cluster_id'] == -1])
        logger.info(f"  Total users: {len(clusters_df)}")
        logger.info(f"  Clustered users: {clustered_users}")
        logger.info(f"  Unclustered users: {unclustered_users}")
    
    if len(cluster_summary_df) > 0:
        logger.info(f"  Total clusters: {len(cluster_summary_df)}")
        logger.info(f"  Mean cluster size: {cluster_summary_df['num_users'].mean():.2f}")
        logger.info(f"  Median cluster size: {cluster_summary_df['num_users'].median():.2f}")
        logger.info(f"  Max cluster size: {cluster_summary_df['num_users'].max()}")
        logger.info(f"  Mean density: {cluster_summary_df['density'].mean():.3f}")
        logger.info(f"  Mean avg_edge_weight: {cluster_summary_df['avg_edge_weight'].mean():.3f}")
        
        if 'suspiciousness_score' in cluster_summary_df.columns:
            logger.info(f"  Top 3 clusters by suspiciousness score:")
            top_clusters = cluster_summary_df.head(3)
            for _, row in top_clusters.iterrows():
                logger.info(f"    Cluster {int(row['cluster_id'])}: "
                          f"size={int(row['num_users'])}, "
                          f"density={row['density']:.3f}, "
                          f"score={row['suspiciousness_score']:.3f}")
    
    if len(cluster_edges_df) > 0:
        logger.info(f"  Total cluster edges: {len(cluster_edges_df)}")
    
    logger.info("="*60)
    logger.info("\nClustering complete!")


if __name__ == '__main__':
    main()

