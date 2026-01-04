"""
Visualize user coordination network graph.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class NetworkGraphVisualizer:
    """
    Creates user coordination network graphs.

    Nodes = users, edges = coordination (weighted by match_count or avg_similarity).

    Supports:
    - Interactive HTML (pyvis)
    - Static PNG/PDF (matplotlib + networkx layout)
    """

    def __init__(
        self,
        max_nodes: int = 500,
        max_edges: int = 2000,
        weight_column: str = 'match_count',
        layout: str = 'spring'
    ):
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.weight_column = weight_column
        self.layout = layout

    def plot(
        self,
        user_pairs: pd.DataFrame,
        output_path: Path,
        format: str = 'html',
        title: Optional[str] = None
    ) -> Path:
        """
        Generate network graph visualization.

        Args:
            user_pairs: DataFrame with user_a, user_b, match_count, avg_similarity
            output_path: Output file path (without extension)
            format: 'html', 'png', or 'pdf'
            title: Chart title

        Returns:
            Path to generated file
        """
        output_path = Path(output_path)

        # Filter to manageable size
        if len(user_pairs) > self.max_edges:
            user_pairs = user_pairs.nlargest(self.max_edges, self.weight_column)
            logger.info(f"Filtered to top {self.max_edges} edges by {self.weight_column}")

        if format == 'html':
            return self._plot_interactive(user_pairs, output_path, title)
        else:
            return self._plot_static(user_pairs, output_path, format, title)

    def _plot_interactive(
        self,
        user_pairs: pd.DataFrame,
        output_path: Path,
        title: Optional[str]
    ) -> Path:
        """Generate interactive HTML network using pyvis."""
        try:
            from pyvis.network import Network
        except ImportError:
            logger.warning("pyvis not installed, falling back to static plot")
            return self._plot_static(user_pairs, output_path, 'png', title)

        net = Network(
            height="800px",
            width="100%",
            bgcolor="#ffffff",
            font_color="black",
            notebook=False
        )

        # Calculate node degrees for sizing
        all_users = pd.concat([user_pairs['user_a'], user_pairs['user_b']])
        node_degrees = all_users.value_counts().to_dict()

        # Limit nodes if needed
        if len(node_degrees) > self.max_nodes:
            top_users = set(list(node_degrees.keys())[:self.max_nodes])
            user_pairs = user_pairs[
                (user_pairs['user_a'].isin(top_users)) &
                (user_pairs['user_b'].isin(top_users))
            ]
            node_degrees = {k: v for k, v in node_degrees.items() if k in top_users}
            logger.info(f"Filtered to top {self.max_nodes} nodes by degree")

        # Add nodes
        max_degree = max(node_degrees.values()) if node_degrees else 1
        for user, degree in node_degrees.items():
            size = 10 + 30 * (degree / max_degree)
            net.add_node(
                str(user),
                label=str(user)[:15],
                title=f"User: {user}<br>Connections: {degree}",
                size=size
            )

        # Add edges
        weight_col = self.weight_column if self.weight_column in user_pairs.columns else 'match_count'
        max_weight = user_pairs[weight_col].max() if len(user_pairs) > 0 else 1

        for _, row in user_pairs.iterrows():
            weight = row.get(weight_col, 1)
            width = 1 + 4 * (weight / max_weight)

            edge_title = f"Matches: {row.get('match_count', 'N/A')}"
            if 'avg_similarity' in row:
                edge_title += f"<br>Avg Similarity: {row['avg_similarity']:.3f}"

            net.add_edge(
                str(row['user_a']),
                str(row['user_b']),
                value=float(weight),
                title=edge_title,
                width=width
            )

        # Configure physics
        net.set_options("""
        {
            "physics": {
                "enabled": true,
                "stabilization": {
                    "enabled": true,
                    "iterations": 100
                },
                "barnesHut": {
                    "gravitationalConstant": -2000,
                    "springLength": 100,
                    "springConstant": 0.04
                }
            },
            "interaction": {
                "hover": true,
                "tooltipDelay": 100
            }
        }
        """)

        output_file = output_path.with_suffix('.html')

        # Generate HTML
        net.save_graph(str(output_file))

        # Add title to HTML if provided
        if title:
            with open(output_file, 'r') as f:
                html_content = f.read()
            html_content = html_content.replace(
                '<body>',
                f'<body><h2 style="text-align:center;font-family:Arial;">{title}</h2>'
            )
            with open(output_file, 'w') as f:
                f.write(html_content)

        logger.info(f"Saved interactive network to {output_file}")
        return output_file

    def _plot_static(
        self,
        user_pairs: pd.DataFrame,
        output_path: Path,
        format: str,
        title: Optional[str]
    ) -> Path:
        """Generate static PNG/PDF using networkx + matplotlib."""
        import matplotlib.pyplot as plt

        try:
            import networkx as nx
        except ImportError:
            raise ImportError("networkx is required for static network plots")

        # Build networkx graph
        G = nx.Graph()

        weight_col = self.weight_column if self.weight_column in user_pairs.columns else 'match_count'

        for _, row in user_pairs.iterrows():
            G.add_edge(
                str(row['user_a']),
                str(row['user_b']),
                weight=float(row.get(weight_col, 1))
            )

        if len(G.nodes()) == 0:
            logger.warning("No nodes to plot")
            # Create empty figure
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', fontsize=14)
            ax.axis('off')
            output_file = output_path.with_suffix(f'.{format}')
            fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            return output_file

        # Compute layout
        if self.layout == 'spring':
            pos = nx.spring_layout(G, k=2 / np.sqrt(len(G.nodes())), iterations=50, seed=42)
        elif self.layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        elif self.layout == 'circular':
            pos = nx.circular_layout(G)
        else:
            pos = nx.spring_layout(G, seed=42)

        # Draw
        fig, ax = plt.subplots(figsize=(12, 10))

        # Node sizes based on degree
        degrees = dict(G.degree())
        max_degree = max(degrees.values()) if degrees else 1
        node_sizes = [100 + 400 * (degrees[n] / max_degree) for n in G.nodes()]

        # Edge widths based on weight
        edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
        max_weight = max(edge_weights) if edge_weights else 1
        edge_widths = [0.5 + 3 * (w / max_weight) for w in edge_weights]

        # Draw edges
        nx.draw_networkx_edges(
            G, pos,
            width=edge_widths,
            alpha=0.4,
            edge_color='#666666',
            ax=ax
        )

        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color='#1f77b4',
            alpha=0.8,
            ax=ax
        )

        # Draw labels for high-degree nodes only
        high_degree_nodes = {n: n[:12] for n, d in degrees.items() if d >= max_degree * 0.3}
        if len(high_degree_nodes) > 20:
            # Too many, only show top 20
            sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:20]
            high_degree_nodes = {n: n[:12] for n, _ in sorted_nodes}

        nx.draw_networkx_labels(
            G, pos,
            labels=high_degree_nodes,
            font_size=8,
            ax=ax
        )

        # Title and legend
        graph_title = title or f"User Coordination Network ({len(G.nodes()):,} users, {len(G.edges()):,} edges)"
        ax.set_title(graph_title, fontsize=14, fontweight='bold')
        ax.axis('off')

        # Add stats box
        stats_text = f"Nodes: {len(G.nodes()):,}\nEdges: {len(G.edges()):,}\nAvg Degree: {np.mean(list(degrees.values())):.1f}"
        ax.text(
            0.02, 0.02, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

        output_file = output_path.with_suffix(f'.{format}')
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        logger.info(f"Saved network graph to {output_file}")
        return output_file
