"""
Clusterer for pruning and community detection on user similarity graphs.

Takes Phase 4 user edges, applies pruning, and detects communities using
Leiden or Louvain algorithms.
"""

import numpy as np
import pandas as pd
import igraph as ig
import leidenalg
from typing import Dict, List, Optional, Tuple
import logging

from .utils import (
    edges_to_igraph,
    igraph_to_edges,
    compute_cluster_statistics,
    compute_node_statistics,
    rank_clusters,
    get_top_users_by_degree
)

logger = logging.getLogger(__name__)


class Clusterer:
    """
    Clusters user similarity graph through pruning and community detection.
    
    Pipeline:
    1. Edge thresholding (drop weak edges)
    2. Optional node pruning (k-core or degree filtering)
    3. Community detection (Leiden or Louvain)
    4. Post-processing (remove tiny clusters, compute stats, rank)
    """
    
    def __init__(
        self,
        edge_weight_threshold: Optional[float] = None,
        edge_match_count_threshold: Optional[int] = None,
        pruning_method: str = 'kcore',
        pruning_param: int = 2,
        clustering_algorithm: str = 'leiden',
        resolution: float = 1.0,
        min_cluster_size: int = 3,
        compute_centrality: bool = False
    ):
        """
        Initialize clusterer.
        
        Args:
            edge_weight_threshold: Minimum edge weight to keep (None = no threshold)
            edge_match_count_threshold: Minimum match_count to keep (None = no threshold)
            pruning_method: 'none', 'degree', or 'kcore' (default: 'kcore')
            pruning_param: Parameter for pruning (k for k-core, min_degree for degree)
            clustering_algorithm: 'leiden' or 'louvain' (default: 'leiden')
            resolution: Resolution parameter for Leiden/Louvain (default: 1.0)
            min_cluster_size: Minimum cluster size to keep (default: 3)
            compute_centrality: Whether to compute pagerank/betweenness (default: False)
        """
        self.edge_weight_threshold = edge_weight_threshold
        self.edge_match_count_threshold = edge_match_count_threshold
        self.pruning_method = pruning_method
        self.pruning_param = pruning_param
        self.clustering_algorithm = clustering_algorithm
        self.resolution = resolution
        self.min_cluster_size = min_cluster_size
        self.compute_centrality = compute_centrality
        
        # Validate pruning method
        if pruning_method not in ['none', 'degree', 'kcore']:
            raise ValueError(f"pruning_method must be 'none', 'degree', or 'kcore', got '{pruning_method}'")
        
        # Validate clustering algorithm
        if clustering_algorithm not in ['leiden', 'louvain']:
            raise ValueError(f"clustering_algorithm must be 'leiden' or 'louvain', got '{clustering_algorithm}'")
    
    def apply_edge_thresholding(self, edges_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply edge thresholding to drop weak edges.
        
        Args:
            edges_df: DataFrame with user edges
            
        Returns:
            Filtered DataFrame
        """
        if len(edges_df) == 0:
            return edges_df
        
        df = edges_df.copy()
        initial_count = len(df)
        
        # Apply weight threshold
        if self.edge_weight_threshold is not None:
            if 'weight' not in df.columns:
                logger.warning("edge_weight_threshold specified but 'weight' column not found")
            else:
                df = df[df['weight'] >= self.edge_weight_threshold]
                logger.info(f"After weight >= {self.edge_weight_threshold}: {len(df)} edges (dropped {initial_count - len(df)})")
        
        # Apply match_count threshold
        if self.edge_match_count_threshold is not None:
            if 'match_count' not in df.columns:
                logger.warning("edge_match_count_threshold specified but 'match_count' column not found")
            else:
                before_count = len(df)
                df = df[df['match_count'] >= self.edge_match_count_threshold]
                logger.info(f"After match_count >= {self.edge_match_count_threshold}: {len(df)} edges (dropped {before_count - len(df)})")
        
        logger.info(f"Edge thresholding: {initial_count} -> {len(df)} edges")
        return df.reset_index(drop=True)
    
    def apply_node_pruning(
        self,
        edges_df: pd.DataFrame,
        weight_col: str = 'weight'
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Apply node pruning (k-core or degree filtering).
        
        Args:
            edges_df: DataFrame with user edges
            weight_col: Name of weight column (default: 'weight')
            
        Returns:
            Tuple of (pruned_edges_df, node_stats_df)
        """
        if len(edges_df) == 0:
            return edges_df, pd.DataFrame()
        
        if self.pruning_method == 'none':
            logger.info("Skipping node pruning")
            return edges_df, pd.DataFrame()
        
        # Convert to igraph
        g = edges_to_igraph(edges_df, weight_col=weight_col)
        
        if g.vcount() == 0:
            logger.warning("Empty graph, skipping node pruning")
            return edges_df, pd.DataFrame()
        
        # Apply pruning
        if self.pruning_method == 'kcore':
            # Compute k-core decomposition
            core_numbers = g.core_number()
            g.vs['core_number'] = core_numbers
            
            # Keep nodes in k-core >= pruning_param
            nodes_to_keep = [
                v.index for v in g.vs
                if core_numbers[v.index] >= self.pruning_param
            ]
            
            if not nodes_to_keep:
                logger.warning(f"No nodes in {self.pruning_param}-core, keeping all nodes")
                nodes_to_keep = list(range(g.vcount()))
            
            # Subgraph
            g_pruned = g.subgraph(nodes_to_keep)
            logger.info(f"k-core pruning (k>={self.pruning_param}): {g.vcount()} -> {g_pruned.vcount()} nodes")
            
        elif self.pruning_method == 'degree':
            # Filter by degree
            degrees = g.degree()
            nodes_to_keep = [
                v.index for v in g.vs
                if degrees[v.index] >= self.pruning_param
            ]
            
            if not nodes_to_keep:
                logger.warning(f"No nodes with degree >= {self.pruning_param}, keeping all nodes")
                nodes_to_keep = list(range(g.vcount()))
            
            # Subgraph
            g_pruned = g.subgraph(nodes_to_keep)
            logger.info(f"Degree pruning (degree>={self.pruning_param}): {g.vcount()} -> {g_pruned.vcount()} nodes")
        
        # Convert back to DataFrame
        pruned_edges = igraph_to_edges(g_pruned, weight_col=weight_col)
        
        # Create node stats DataFrame
        node_stats = []
        for v in g_pruned.vs:
            node_stats.append({
                'user_id': v['name'],
                'degree': v.degree(),
                'core_number': v['core_number'] if 'core_number' in v.attributes() else None
            })
        node_stats_df = pd.DataFrame(node_stats)
        
        return pruned_edges, node_stats_df
    
    def detect_communities(
        self,
        edges_df: pd.DataFrame,
        weight_col: str = 'weight'
    ) -> Dict[str, int]:
        """
        Detect communities using Leiden or Louvain algorithm.
        
        Args:
            edges_df: DataFrame with user edges
            weight_col: Name of weight column (default: 'weight')
            
        Returns:
            Dictionary mapping user_id -> cluster_id
        """
        if len(edges_df) == 0:
            logger.warning("Empty edge DataFrame, returning empty cluster assignments")
            return {}
        
        # Convert to igraph
        g = edges_to_igraph(edges_df, weight_col=weight_col)
        
        if g.vcount() == 0:
            logger.warning("Empty graph, returning empty cluster assignments")
            return {}
        
        if g.ecount() == 0:
            logger.warning("Graph has no edges, all nodes will be unclustered")
            return {v['name']: -1 for v in g.vs}
        
        # Run community detection
        if self.clustering_algorithm == 'leiden':
            try:
                partition = leidenalg.find_partition(
                    g,
                    leidenalg.ModularityVertexPartition,
                    resolution_parameter=self.resolution,
                    weights='weight' if 'weight' in g.es.attributes() else None,
                    seed=42  # For reproducibility
                )
            except Exception as e:
                logger.error(f"Leiden algorithm failed: {e}")
                raise
        elif self.clustering_algorithm == 'louvain':
            try:
                partition = g.community_multilevel(
                    weights='weight' if 'weight' in g.es.attributes() else None,
                    resolution=self.resolution
                )
            except Exception as e:
                logger.error(f"Louvain algorithm failed: {e}")
                raise
        
        # Create cluster assignments
        cluster_assignments = {}
        for i, v in enumerate(g.vs):
            user_id = v['name']
            cluster_id = partition.membership[i]
            cluster_assignments[user_id] = cluster_id
        
        num_clusters = len(set(cluster_assignments.values()))
        logger.info(f"Detected {num_clusters} communities using {self.clustering_algorithm}")
        
        return cluster_assignments
    
    def post_process_clusters(
        self,
        edges_df: pd.DataFrame,
        cluster_assignments: Dict[str, int],
        node_stats_df: Optional[pd.DataFrame] = None
    ) -> Tuple[Dict[str, int], pd.DataFrame, pd.DataFrame]:
        """
        Post-process clusters: remove tiny clusters, compute stats, rank.
        
        Args:
            edges_df: DataFrame with user edges
            cluster_assignments: Dictionary mapping user_id -> cluster_id
            node_stats_df: Optional DataFrame with node statistics
            
        Returns:
            Tuple of (filtered_assignments, cluster_summary_df, node_stats_df)
        """
        if not cluster_assignments:
            return {}, pd.DataFrame(), pd.DataFrame()
        
        # Remove clusters below minimum size
        cluster_sizes = {}
        for user_id, cluster_id in cluster_assignments.items():
            cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1
        
        # Filter assignments
        filtered_assignments = {
            user_id: cluster_id
            for user_id, cluster_id in cluster_assignments.items()
            if cluster_sizes.get(cluster_id, 0) >= self.min_cluster_size
        }
        
        # Mark removed clusters as unclustered (-1)
        for user_id in cluster_assignments:
            if user_id not in filtered_assignments:
                filtered_assignments[user_id] = -1
        
        num_removed = len(cluster_assignments) - len([c for c in filtered_assignments.values() if c != -1])
        if num_removed > 0:
            logger.info(f"Removed {num_removed} users from clusters below size {self.min_cluster_size}")
        
        # Compute cluster statistics
        cluster_summary = compute_cluster_statistics(
            edges_df,
            filtered_assignments,
            weight_col='weight'
        )
        
        # Add top users by degree to cluster summary
        if len(cluster_summary) > 0:
            top_users_list = []
            for _, row in cluster_summary.iterrows():
                top_users = get_top_users_by_degree(
                    edges_df,
                    row['cluster_id'],
                    filtered_assignments,
                    top_k=5
                )
                top_users_list.append(top_users)
            cluster_summary['top_users_by_degree'] = top_users_list
        
        # Rank clusters
        if len(cluster_summary) > 0:
            cluster_summary = rank_clusters(cluster_summary)
        
        # Compute node statistics
        if node_stats_df is None or len(node_stats_df) == 0:
            # Create basic node stats
            node_stats = []
            for user_id, cluster_id in filtered_assignments.items():
                node_stats.append({
                    'user_id': user_id,
                    'cluster_id': cluster_id
                })
            node_stats_df = pd.DataFrame(node_stats)
        
        # Add cluster_size to node stats
        cluster_sizes = {}
        for user_id, cluster_id in filtered_assignments.items():
            if cluster_id not in cluster_sizes:
                cluster_sizes[cluster_id] = 0
            cluster_sizes[cluster_id] += 1
        
        node_stats_df['cluster_size'] = node_stats_df['cluster_id'].map(cluster_sizes)
        node_stats_df['cluster_size'] = node_stats_df['cluster_size'].fillna(0).astype(int)
        
        # If compute_centrality was requested, add it now
        if self.compute_centrality and len(edges_df) > 0:
            g = edges_to_igraph(edges_df, weight_col='weight')
            if g.vcount() > 0:
                centrality_stats = compute_node_statistics(
                    g,
                    filtered_assignments,
                    compute_centrality=True
                )
                # Merge centrality stats
                centrality_cols = ['user_id']
                if 'pagerank' in centrality_stats.columns:
                    centrality_cols.append('pagerank')
                if 'betweenness_centrality' in centrality_stats.columns:
                    centrality_cols.append('betweenness_centrality')
                
                if len(centrality_cols) > 1:  # More than just user_id
                    node_stats_df = node_stats_df.merge(
                        centrality_stats[centrality_cols],
                        on='user_id',
                        how='left'
                    )
        
        return filtered_assignments, cluster_summary, node_stats_df
    
    def run_pipeline(self, edges_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Run complete clustering pipeline.
        
        Args:
            edges_df: DataFrame with user edges from Phase 4
            
        Returns:
            Dictionary with keys:
            - 'clusters': User-to-cluster assignments
            - 'cluster_summary': Per-cluster statistics
            - 'cluster_edges': Edges within clusters
            - 'node_stats': Node-level statistics (optional)
        """
        logger.info("Starting clustering pipeline...")
        
        # Step 1: Edge thresholding
        logger.info("Step 1: Applying edge thresholding...")
        edges_pruned = self.apply_edge_thresholding(edges_df)
        
        if len(edges_pruned) == 0:
            logger.warning("No edges remaining after thresholding")
            return {
                'clusters': pd.DataFrame(),
                'cluster_summary': pd.DataFrame(),
                'cluster_edges': pd.DataFrame(),
                'node_stats': pd.DataFrame()
            }
        
        # Step 2: Node pruning
        logger.info(f"Step 2: Applying node pruning (method: {self.pruning_method})...")
        edges_pruned, node_stats_df = self.apply_node_pruning(edges_pruned)
        
        if len(edges_pruned) == 0:
            logger.warning("No edges remaining after node pruning")
            return {
                'clusters': pd.DataFrame(),
                'cluster_summary': pd.DataFrame(),
                'cluster_edges': pd.DataFrame(),
                'node_stats': node_stats_df
            }
        
        # Step 3: Community detection
        logger.info(f"Step 3: Detecting communities ({self.clustering_algorithm})...")
        cluster_assignments = self.detect_communities(edges_pruned)
        
        if not cluster_assignments:
            logger.warning("No clusters detected")
            return {
                'clusters': pd.DataFrame(),
                'cluster_summary': pd.DataFrame(),
                'cluster_edges': pd.DataFrame(),
                'node_stats': node_stats_df
            }
        
        # Step 4: Post-processing
        logger.info("Step 4: Post-processing clusters...")
        filtered_assignments, cluster_summary, node_stats = self.post_process_clusters(
            edges_pruned,
            cluster_assignments,
            node_stats_df
        )
        
        # Create clusters DataFrame
        clusters_df = pd.DataFrame([
            {'user_id': user_id, 'cluster_id': cluster_id}
            for user_id, cluster_id in filtered_assignments.items()
        ])
        
        # Merge with node stats
        if len(node_stats) > 0:
            # Build list of columns to merge
            merge_cols = ['user_id', 'cluster_size']
            if 'degree' in node_stats.columns:
                merge_cols.append('degree')
            if 'core_number' in node_stats.columns:
                merge_cols.append('core_number')
            if 'pagerank' in node_stats.columns:
                merge_cols.append('pagerank')
            if 'betweenness_centrality' in node_stats.columns:
                merge_cols.append('betweenness_centrality')
            
            clusters_df = clusters_df.merge(
                node_stats[merge_cols],
                on='user_id',
                how='left'
            )
        else:
            # Add cluster_size from cluster_summary
            if len(cluster_summary) > 0:
                cluster_sizes = dict(zip(cluster_summary['cluster_id'], cluster_summary['num_users']))
                clusters_df['cluster_size'] = clusters_df['cluster_id'].map(cluster_sizes)
                clusters_df['cluster_size'] = clusters_df['cluster_size'].fillna(0).astype(int)
        
        # Create cluster_edges DataFrame (edges within clusters)
        cluster_edges_list = []
        for _, edge in edges_pruned.iterrows():
            user_u = edge['user_u']
            user_v = edge['user_v']
            cluster_u = filtered_assignments.get(user_u, -1)
            cluster_v = filtered_assignments.get(user_v, -1)
            
            if cluster_u == cluster_v and cluster_u != -1:
                edge_dict = edge.to_dict()
                edge_dict['cluster_id'] = cluster_u
                edge_dict['user_id_1'] = user_u
                edge_dict['user_id_2'] = user_v
                cluster_edges_list.append(edge_dict)
        
        cluster_edges_df = pd.DataFrame(cluster_edges_list) if cluster_edges_list else pd.DataFrame()
        
        logger.info("Clustering pipeline complete!")
        logger.info(f"  Total clusters: {len(cluster_summary)}")
        logger.info(f"  Total users clustered: {len(clusters_df[clusters_df['cluster_id'] != -1])}")
        logger.info(f"  Total cluster edges: {len(cluster_edges_df)}")
        
        return {
            'clusters': clusters_df,
            'cluster_summary': cluster_summary,
            'cluster_edges': cluster_edges_df,
            'node_stats': node_stats
        }

