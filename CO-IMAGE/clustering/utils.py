"""
Utilities for graph clustering.

Provides graph construction, statistics computation, and cluster ranking functions.
"""

import numpy as np
import pandas as pd
import igraph as ig
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def edges_to_igraph(edges_df: pd.DataFrame, weight_col: str = 'weight') -> ig.Graph:
    """
    Convert edge DataFrame to igraph Graph object.
    
    Args:
        edges_df: DataFrame with columns 'user_u', 'user_v', and weight_col
        weight_col: Name of column to use as edge weights (default: 'weight')
        
    Returns:
        igraph Graph object with edges and weights
    """
    if len(edges_df) == 0:
        logger.warning("Empty edge DataFrame, creating empty graph")
        return ig.Graph()
    
    # Get unique nodes and create mapping
    nodes_u = edges_df['user_u'].unique()
    nodes_v = edges_df['user_v'].unique()
    all_nodes = pd.unique(pd.concat([pd.Series(nodes_u), pd.Series(nodes_v)]))
    
    # Create node name to index mapping
    node_to_idx = {str(node): i for i, node in enumerate(all_nodes)}
    
    # Create graph from edge list with integer indices
    edge_list = [
        (node_to_idx[str(row['user_u'])], node_to_idx[str(row['user_v'])])
        for _, row in edges_df.iterrows()
    ]
    
    # Get weights if column exists
    if weight_col in edges_df.columns:
        weights = edges_df[weight_col].tolist()
    else:
        logger.warning(f"Weight column '{weight_col}' not found, using uniform weights")
        weights = [1.0] * len(edge_list)
    
    # Create graph with integer indices
    g = ig.Graph(edges=edge_list, directed=False, n=len(all_nodes))
    
    # Set vertex names
    g.vs['name'] = [str(node) for node in all_nodes]
    
    # Set edge weights
    if weights:
        g.es['weight'] = weights
    
    return g


def igraph_to_edges(g: ig.Graph, weight_col: str = 'weight') -> pd.DataFrame:
    """
    Convert igraph Graph to edge DataFrame.
    
    Args:
        g: igraph Graph object
        weight_col: Name for weight column in output (default: 'weight')
        
    Returns:
        DataFrame with columns 'user_u', 'user_v', and weight_col
    """
    if g.ecount() == 0:
        return pd.DataFrame(columns=['user_u', 'user_v', weight_col])
    
    edges = []
    for e in g.es:
        source = g.vs[e.source]['name']
        target = g.vs[e.target]['name']
        weight = e[weight_col] if weight_col in e.attributes() else 1.0
        edges.append({
            'user_u': source,
            'user_v': target,
            weight_col: weight
        })
    
    return pd.DataFrame(edges)


def compute_cluster_statistics(
    edges_df: pd.DataFrame,
    cluster_assignments: Dict[str, int],
    weight_col: str = 'weight'
) -> pd.DataFrame:
    """
    Compute statistics for each cluster.
    
    Args:
        edges_df: DataFrame with user edges (columns: user_u, user_v, weight, etc.)
        cluster_assignments: Dictionary mapping user_id -> cluster_id
        weight_col: Name of weight column (default: 'weight')
        
    Returns:
        DataFrame with one row per cluster containing statistics
    """
    # Create cluster assignment DataFrame
    cluster_df = pd.DataFrame([
        {'user_id': user_id, 'cluster_id': cluster_id}
        for user_id, cluster_id in cluster_assignments.items()
    ])
    
    # Add cluster assignments to edges
    edges_with_cluster = edges_df.copy()
    edges_with_cluster['cluster_u'] = edges_with_cluster['user_u'].map(cluster_assignments)
    edges_with_cluster['cluster_v'] = edges_with_cluster['user_v'].map(cluster_assignments)
    
    # Filter to intra-cluster edges only
    intra_cluster_edges = edges_with_cluster[
        edges_with_cluster['cluster_u'] == edges_with_cluster['cluster_v']
    ].copy()
    
    # Group by cluster
    cluster_stats = []
    
    for cluster_id in cluster_df['cluster_id'].unique():
        if cluster_id == -1:  # Skip unclustered nodes
            continue
        
        cluster_users = cluster_df[cluster_df['cluster_id'] == cluster_id]['user_id'].tolist()
        cluster_edges = intra_cluster_edges[intra_cluster_edges['cluster_u'] == cluster_id]
        
        num_users = len(cluster_users)
        num_edges = len(cluster_edges)
        
        # Compute density (edges / max_possible_edges)
        max_edges = num_users * (num_users - 1) / 2 if num_users > 1 else 0
        density = num_edges / max_edges if max_edges > 0 else 0.0
        
        # Compute average edge weight
        avg_weight = cluster_edges[weight_col].mean() if num_edges > 0 else 0.0
        
        # Compute other statistics
        stats = {
            'cluster_id': cluster_id,
            'num_users': num_users,
            'num_edges': num_edges,
            'density': density,
            'avg_edge_weight': avg_weight,
        }
        
        # Add match_count statistics if available
        if 'match_count' in cluster_edges.columns:
            stats['total_match_count'] = cluster_edges['match_count'].sum()
            stats['avg_match_count'] = cluster_edges['match_count'].mean()
        
        # Add topm_mean statistics if available
        if 'topm_mean' in cluster_edges.columns:
            stats['avg_topm_mean'] = cluster_edges['topm_mean'].mean()
        
        # Add mean_sim statistics if available
        if 'mean_sim' in cluster_edges.columns:
            stats['avg_mean_sim'] = cluster_edges['mean_sim'].mean()
        
        cluster_stats.append(stats)
    
    if not cluster_stats:
        return pd.DataFrame()
    
    return pd.DataFrame(cluster_stats)


def compute_node_statistics(
    g: ig.Graph,
    cluster_assignments: Dict[str, int],
    compute_centrality: bool = True
) -> pd.DataFrame:
    """
    Compute node-level statistics including degree and optional centrality measures.
    
    Args:
        g: igraph Graph object
        cluster_assignments: Dictionary mapping user_id -> cluster_id
        compute_centrality: Whether to compute pagerank and betweenness (default: True)
        
    Returns:
        DataFrame with one row per node containing statistics
    """
    node_stats = []
    
    for v in g.vs:
        user_id = v['name']
        cluster_id = cluster_assignments.get(user_id, -1)
        
        stats = {
            'user_id': user_id,
            'cluster_id': cluster_id,
            'degree': v.degree(),
        }
        
        # Add core number if available
        if 'core_number' in v.attributes():
            stats['core_number'] = v['core_number']
        
        # Compute centrality measures if requested
        if compute_centrality:
            try:
                stats['pagerank'] = g.pagerank(vertices=[v.index], directed=False)[0]
            except:
                stats['pagerank'] = 0.0
            
            try:
                # Betweenness can be slow, compute only if graph is small
                if g.vcount() < 10000:
                    stats['betweenness_centrality'] = g.betweenness(vertices=[v.index], directed=False)[0]
                else:
                    stats['betweenness_centrality'] = 0.0
            except:
                stats['betweenness_centrality'] = 0.0
        
        node_stats.append(stats)
    
    df = pd.DataFrame(node_stats)
    
    # Add cluster_size
    cluster_sizes = df.groupby('cluster_id').size().to_dict()
    df['cluster_size'] = df['cluster_id'].map(cluster_sizes)
    
    return df


def rank_clusters(
    cluster_summary_df: pd.DataFrame,
    density_weight: float = 1.0,
    weight_weight: float = 1.0,
    size_weight: float = 0.5
) -> pd.DataFrame:
    """
    Rank clusters by a "suspiciousness" score.
    
    Score combines density, average edge weight, and size.
    
    Args:
        cluster_summary_df: DataFrame from compute_cluster_statistics
        density_weight: Weight for density in score (default: 1.0)
        weight_weight: Weight for avg_edge_weight in score (default: 1.0)
        size_weight: Weight for size (log-scaled) in score (default: 0.5)
        
    Returns:
        DataFrame with added 'suspiciousness_score' and sorted by score (descending)
    """
    df = cluster_summary_df.copy()
    
    # Normalize features to [0, 1] range
    if df['density'].max() > 0:
        df['density_norm'] = df['density'] / df['density'].max()
    else:
        df['density_norm'] = 0.0
    
    if df['avg_edge_weight'].max() > 0:
        df['weight_norm'] = df['avg_edge_weight'] / df['avg_edge_weight'].max()
    else:
        df['weight_norm'] = 0.0
    
    # Log-scale size to avoid huge clusters dominating
    df['size_log'] = np.log1p(df['num_users'])
    if df['size_log'].max() > 0:
        df['size_norm'] = df['size_log'] / df['size_log'].max()
    else:
        df['size_norm'] = 0.0
    
    # Compute suspiciousness score
    df['suspiciousness_score'] = (
        density_weight * df['density_norm'] +
        weight_weight * df['weight_norm'] +
        size_weight * df['size_norm']
    )
    
    # Sort by score descending
    df = df.sort_values('suspiciousness_score', ascending=False).reset_index(drop=True)
    
    return df


def get_top_users_by_degree(
    edges_df: pd.DataFrame,
    cluster_id: int,
    cluster_assignments: Dict[str, int],
    top_k: int = 5
) -> List[str]:
    """
    Get top K users by degree within a cluster.
    
    Args:
        edges_df: DataFrame with user edges
        cluster_id: Cluster identifier
        cluster_assignments: Dictionary mapping user_id -> cluster_id
        top_k: Number of top users to return (default: 5)
        
    Returns:
        List of user_ids sorted by degree (descending)
    """
    # Get users in cluster
    cluster_users = [
        user_id for user_id, cid in cluster_assignments.items()
        if cid == cluster_id
    ]
    
    if not cluster_users:
        return []
    
    # Compute degrees
    all_users = set(edges_df['user_u'].unique()) | set(edges_df['user_v'].unique())
    degrees = {}
    
    for user in cluster_users:
        if user not in all_users:
            degrees[user] = 0
            continue
        
        # Count edges involving this user within the cluster
        user_edges = edges_df[
            ((edges_df['user_u'] == user) & (edges_df['user_v'].isin(cluster_users))) |
            ((edges_df['user_v'] == user) & (edges_df['user_u'].isin(cluster_users)))
        ]
        degrees[user] = len(user_edges)
    
    # Sort by degree and return top K
    sorted_users = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    return [user_id for user_id, _ in sorted_users[:top_k]]

