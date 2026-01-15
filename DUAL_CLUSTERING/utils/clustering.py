"""
Simple Leiden Clustering for M4 Dual Clustering Pipeline

Performs community detection on user graphs.
"""

import pandas as pd
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SimpleLeidenClustering:
    """
    Leiden algorithm for community detection.

    Finds communities in the user similarity graph.
    """

    def __init__(
        self,
        resolution: float = 1.0,
        min_cluster_size: int = 3
    ):
        """
        Initialize Leiden clustering.

        Args:
            resolution: Resolution parameter (higher = more clusters)
            min_cluster_size: Minimum cluster size to keep
        """
        self.resolution = resolution
        self.min_cluster_size = min_cluster_size
        logger.info(
            f"Initialized LeidenClustering: resolution={resolution}, "
            f"min_size={min_cluster_size}"
        )

    def fit(self, edges_df: pd.DataFrame) -> pd.DataFrame:
        """
        Cluster users based on graph edges.

        Args:
            edges_df: DataFrame with columns: user_id_1, user_id_2, weight

        Returns:
            DataFrame with columns: user_id, cluster_id, cluster_score
        """
        if len(edges_df) == 0:
            return pd.DataFrame()

        try:
            import igraph as ig
            import leidenalg
        except ImportError:
            raise ImportError(
                "igraph and leidenalg required. Install with: "
                "pip install igraph leidenalg"
            )

        # Build igraph
        all_users = list(set(
            edges_df['user_id_1'].tolist() +
            edges_df['user_id_2'].tolist()
        ))
        user_to_idx = {u: i for i, u in enumerate(all_users)}

        edges = [
            (user_to_idx[row['user_id_1']], user_to_idx[row['user_id_2']])
            for _, row in edges_df.iterrows()
        ]
        weights = edges_df['weight'].tolist()

        g = ig.Graph(n=len(all_users), edges=edges, directed=False)
        g.es['weight'] = weights

        # Run Leiden
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights='weight',
            resolution_parameter=self.resolution
        )

        # Extract cluster assignments
        results = []
        for cluster_id, members in enumerate(partition):
            if len(members) < self.min_cluster_size:
                continue

            # Compute cluster score (average internal edge weight)
            internal_weights = []
            for i, u in enumerate(members):
                for v in members[i+1:]:
                    edge_id = g.get_eid(u, v, error=False)
                    if edge_id >= 0:
                        internal_weights.append(g.es[edge_id]['weight'])

            cluster_score = sum(internal_weights) / len(internal_weights) if internal_weights else 0.5

            for member_idx in members:
                results.append({
                    'user_id': all_users[member_idx],
                    'cluster_id': cluster_id,
                    'cluster_score': cluster_score
                })

        result_df = pd.DataFrame(results)

        if len(result_df) > 0:
            n_clusters = result_df['cluster_id'].nunique()
            logger.info(f"Found {n_clusters} clusters with {len(result_df)} users")

        return result_df
