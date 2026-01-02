"""
Interactive graph visualization for user similarity networks using PyVis.

This module provides tools to visualize user-user edges from the similarity
search pipeline as interactive network graphs, with support for image-level
edge visualization showing file paths.
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging
import glob

try:
    from pyvis.network import Network
except ImportError:
    raise ImportError("PyVis is required. Install with: pip install pyvis")

logger = logging.getLogger(__name__)


class GraphVisualizer:
    """
    Interactive network graph visualizer for user similarity data.
    
    Creates HTML files with zoomable, draggable network graphs showing
    user connections based on image similarity.
    """
    
    def __init__(
        self,
        height: str = "800px",
        width: str = "100%",
        bgcolor: str = "#222222",
        font_color: str = "white",
        directed: bool = False,
        notebook: bool = False,
    ):
        """
        Initialize the graph visualizer.
        
        Args:
            height: Height of the visualization (CSS value)
            width: Width of the visualization (CSS value)
            bgcolor: Background color of the graph
            font_color: Font color for labels
            directed: Whether to show directed edges
            notebook: Whether running in a Jupyter notebook
        """
        self.height = height
        self.width = width
        self.bgcolor = bgcolor
        self.font_color = font_color
        self.directed = directed
        self.notebook = notebook
        
    def _load_file(self, filepath: str) -> pd.DataFrame:
        """Load a CSV or Parquet file."""
        filepath = Path(filepath)
        
        if filepath.suffix == '.parquet':
            return pd.read_parquet(filepath)
        elif filepath.suffix == '.csv':
            return pd.read_csv(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
        
    def load_user_edges(self, filepath: str) -> pd.DataFrame:
        """
        Load user edges from a file.
        
        Args:
            filepath: Path to CSV or Parquet file with user edges
            
        Returns:
            DataFrame with user edges
        """
        df = self._load_file(filepath)
        logger.info(f"Loaded {len(df)} edges from {filepath}")
        return df
    
    def load_image_edges_with_paths(
        self,
        image_edges_path: str,
        embeddings_dir: str,
    ) -> pd.DataFrame:
        """
        Load image edges and enrich with file paths from embeddings metadata.
        
        Args:
            image_edges_path: Path to image_edges.parquet
            embeddings_dir: Path to embeddings directory containing metadata files
            
        Returns:
            DataFrame with image edges including image_path_1 and image_path_2
        """
        # Load image edges
        edges_df = self._load_file(image_edges_path)
        logger.info(f"Loaded {len(edges_df)} image edges")
        
        # Load all metadata files to build image_id -> path mapping
        # IMPORTANT: Must sort files to match the order used by similarity search
        metadata_files = sorted(glob.glob(str(Path(embeddings_dir) / "metadata_*.parquet")))
        
        if not metadata_files:
            logger.warning(f"No metadata files found in {embeddings_dir}")
            return edges_df
        
        # Concatenate all metadata
        metadata_dfs = []
        for mf in metadata_files:
            mdf = pd.read_parquet(mf)
            metadata_dfs.append(mdf)
        
        metadata = pd.concat(metadata_dfs, ignore_index=True)
        logger.info(f"Loaded {len(metadata)} metadata records from {len(metadata_files)} files")
        
        # Build mapping: we need to figure out which column links to image_id
        # The edges use image_id_1, image_id_2 which are indices
        # Create a mapping from index to image_path
        if 'image_path' in metadata.columns:
            # Create index-based mapping
            id_to_path = metadata['image_path'].to_dict()
            
            # Map image IDs to paths
            edges_df['image_path_1'] = edges_df['image_id_1'].map(id_to_path)
            edges_df['image_path_2'] = edges_df['image_id_2'].map(id_to_path)
            
            logger.info("Enriched edges with image paths")
        else:
            logger.warning("No image_path column in metadata")
        
        return edges_df
    
    def create_network(
        self,
        edges_df: pd.DataFrame,
        min_weight: float = 0.0,
        max_edges: Optional[int] = None,
        node_size: int = 10,
        node_size_by: str = 'degree',
        node_size_scale: float = 2.0,
        edge_width_scale: float = 5.0,
        physics_enabled: bool = True,
        layout_algorithm: str = 'forceAtlas2Based',
    ) -> Network:
        """
        Create a PyVis network from user edges.
        
        Args:
            edges_df: DataFrame with columns: user_a, user_b, weight, match_count
            min_weight: Minimum edge weight to include
            max_edges: Maximum number of edges to include (sorted by weight)
            node_size: Base node size in pixels
            node_size_by: How to size nodes ('degree' or 'uniform')
            node_size_scale: Scale factor for degree-based sizing
            edge_width_scale: Scale factor for edge widths
            physics_enabled: Whether to enable physics simulation
            layout_algorithm: Physics layout algorithm
            
        Returns:
            PyVis Network object
        """
        # Filter by minimum weight
        filtered_df = edges_df[edges_df['weight'] >= min_weight].copy()
        
        # Sort by weight and limit edges
        filtered_df = filtered_df.sort_values('weight', ascending=False)
        if max_edges and len(filtered_df) > max_edges:
            filtered_df = filtered_df.head(max_edges)
            logger.info(f"Limited to top {max_edges} edges")
        
        logger.info(f"Creating network with {len(filtered_df)} edges (min_weight={min_weight})")
        
        # Create network
        net = Network(
            height=self.height,
            width=self.width,
            bgcolor=self.bgcolor,
            font_color=self.font_color,
            directed=self.directed,
            notebook=self.notebook,
        )
        
        # Compute node degrees for sizing
        node_degrees: Dict[str, int] = {}
        for _, row in filtered_df.iterrows():
            user_a, user_b = str(row['user_a']), str(row['user_b'])
            node_degrees[user_a] = node_degrees.get(user_a, 0) + 1
            node_degrees[user_b] = node_degrees.get(user_b, 0) + 1
        
        # Add nodes
        for node_id, degree in node_degrees.items():
            if node_size_by == 'degree':
                size = node_size + degree * node_size_scale
            else:
                size = node_size
            
            net.add_node(
                node_id,
                label=node_id,
                size=size,
                title=f"{node_id}\nConnections: {degree}",
            )
        
        # Add edges
        for _, row in filtered_df.iterrows():
            user_a = str(row['user_a'])
            user_b = str(row['user_b'])
            weight = float(row['weight'])
            match_count = int(row.get('match_count', 1))
            
            # Scale edge width by weight
            edge_width = weight * edge_width_scale
            
            # Color edges by weight (green for high, yellow for medium, red for low)
            if weight >= 0.9:
                color = '#00ff00'  # Bright green
            elif weight >= 0.8:
                color = '#88ff00'  # Yellow-green
            elif weight >= 0.7:
                color = '#ffff00'  # Yellow
            else:
                color = '#ff8800'  # Orange
            
            net.add_edge(
                user_a,
                user_b,
                value=edge_width,
                color=color,
                title=f"Similarity: {weight:.3f}\nMatches: {match_count}",
            )
        
        # Configure physics
        if physics_enabled:
            net.set_options(f"""
            var options = {{
                "physics": {{
                    "enabled": true,
                    "solver": "{layout_algorithm}",
                    "{layout_algorithm}": {{
                        "gravitationalConstant": -50,
                        "centralGravity": 0.01,
                        "springLength": 100,
                        "springConstant": 0.08,
                        "damping": 0.4,
                        "avoidOverlap": 0.5
                    }},
                    "stabilization": {{
                        "enabled": true,
                        "iterations": 200
                    }}
                }},
                "nodes": {{
                    "borderWidth": 2,
                    "borderWidthSelected": 4,
                    "color": {{
                        "border": "#ffffff",
                        "background": "#4a90d9",
                        "highlight": {{
                            "border": "#ffffff",
                            "background": "#ff6b6b"
                        }}
                    }},
                    "font": {{
                        "size": 12,
                        "face": "arial"
                    }}
                }},
                "edges": {{
                    "smooth": {{
                        "type": "continuous"
                    }}
                }},
                "interaction": {{
                    "hover": true,
                    "tooltipDelay": 100,
                    "zoomView": true,
                    "dragNodes": true
                }}
            }}
            """)
        else:
            net.toggle_physics(False)
        
        return net
    
    def create_image_network(
        self,
        edges_df: pd.DataFrame,
        min_similarity: float = 0.85,
        max_edges: Optional[int] = 200,
        node_size: int = 8,
        edge_width_scale: float = 3.0,
        physics_enabled: bool = True,
    ) -> Network:
        """
        Create a PyVis network from image-level edges.
        
        Shows individual images as nodes connected by similarity.
        Edge tooltips show file paths for both images.
        
        Args:
            edges_df: DataFrame with image edges (image_id_1, image_id_2, similarity, etc.)
            min_similarity: Minimum similarity to include
            max_edges: Maximum number of edges
            node_size: Size of image nodes
            edge_width_scale: Scale factor for edge widths
            physics_enabled: Whether to enable physics
            
        Returns:
            PyVis Network object
        """
        # Filter by similarity
        filtered_df = edges_df[edges_df['similarity'] >= min_similarity].copy()
        
        # Sort and limit
        filtered_df = filtered_df.sort_values('similarity', ascending=False)
        if max_edges and len(filtered_df) > max_edges:
            filtered_df = filtered_df.head(max_edges)
        
        logger.info(f"Creating image network with {len(filtered_df)} edges (min_similarity={min_similarity})")
        
        # Create network
        net = Network(
            height=self.height,
            width=self.width,
            bgcolor=self.bgcolor,
            font_color=self.font_color,
            directed=False,
            notebook=self.notebook,
        )
        
        # Collect unique images and their users
        image_users: Dict[int, str] = {}
        image_paths: Dict[int, str] = {}
        
        for _, row in filtered_df.iterrows():
            img1, img2 = int(row['image_id_1']), int(row['image_id_2'])
            image_users[img1] = str(row.get('user_id_1', 'unknown'))
            image_users[img2] = str(row.get('user_id_2', 'unknown'))
            
            if 'image_path_1' in row:
                image_paths[img1] = str(row.get('image_path_1', ''))
            if 'image_path_2' in row:
                image_paths[img2] = str(row.get('image_path_2', ''))
        
        # Add nodes (each image is a node)
        for img_id, user_id in image_users.items():
            path = image_paths.get(img_id, '')
            
            # Color nodes by user (hash user_id to get consistent color)
            color_hash = hash(user_id) % 0xFFFFFF
            node_color = f'#{color_hash:06x}'
            
            title = f"Image: {img_id}\nUser: {user_id}"
            if path:
                title += f"\nPath: {path}"
                title += f"\n\n(Click to open image)"
            
            # Create file URL for clicking
            file_url = None
            if path:
                # Convert to absolute path and file:// URL
                abs_path = Path(path).resolve()
                file_url = f"file://{abs_path}"
            
            net.add_node(
                str(img_id),
                label=f"{img_id}",
                size=node_size,
                color=node_color,
                title=title,
                url=file_url,  # Makes node clickable
            )
        
        # Add edges
        for _, row in filtered_df.iterrows():
            img1 = str(int(row['image_id_1']))
            img2 = str(int(row['image_id_2']))
            similarity = float(row['similarity'])
            
            # Edge width by similarity
            edge_width = similarity * edge_width_scale
            
            # Color by similarity
            if similarity >= 0.95:
                color = '#ff0000'  # Red for very high
            elif similarity >= 0.9:
                color = '#00ff00'  # Green
            elif similarity >= 0.85:
                color = '#88ff00'  # Yellow-green
            else:
                color = '#ffff00'  # Yellow
            
            # Build tooltip with paths
            path1 = image_paths.get(int(row['image_id_1']), 'N/A')
            path2 = image_paths.get(int(row['image_id_2']), 'N/A')
            
            title = f"Similarity: {similarity:.4f}"
            title += f"\n\nImage 1: {row['image_id_1']}"
            title += f"\nPath: {path1}"
            title += f"\nUser: {row.get('user_id_1', 'N/A')}"
            title += f"\n\nImage 2: {row['image_id_2']}"
            title += f"\nPath: {path2}"
            title += f"\nUser: {row.get('user_id_2', 'N/A')}"
            
            net.add_edge(
                img1,
                img2,
                value=edge_width,
                color=color,
                title=title,
            )
        
        # Configure physics for image graph
        if physics_enabled:
            net.set_options("""
            var options = {
                "physics": {
                    "enabled": true,
                    "solver": "forceAtlas2Based",
                    "forceAtlas2Based": {
                        "gravitationalConstant": -30,
                        "centralGravity": 0.005,
                        "springLength": 150,
                        "springConstant": 0.05,
                        "damping": 0.5
                    },
                    "stabilization": {
                        "enabled": true,
                        "iterations": 300
                    }
                },
                "nodes": {
                    "borderWidth": 1,
                    "font": {
                        "size": 8,
                        "face": "arial"
                    }
                },
                "edges": {
                    "smooth": {
                        "type": "continuous"
                    }
                },
                "interaction": {
                    "hover": true,
                    "tooltipDelay": 50,
                    "zoomView": true,
                    "dragNodes": true
                }
            }
            """)
        else:
            net.toggle_physics(False)
        
        return net
    
    def visualize(
        self,
        edges_df: pd.DataFrame,
        output_path: str,
        min_weight: float = 0.0,
        max_edges: Optional[int] = None,
        **kwargs,
    ) -> str:
        """
        Create and save an interactive visualization.
        
        Args:
            edges_df: DataFrame with user edges
            output_path: Path to save HTML output
            min_weight: Minimum edge weight to include
            max_edges: Maximum number of edges
            **kwargs: Additional arguments for create_network()
            
        Returns:
            Path to the saved HTML file
        """
        net = self.create_network(
            edges_df,
            min_weight=min_weight,
            max_edges=max_edges,
            **kwargs,
        )
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        net.save_graph(str(output_path))
        logger.info(f"Saved visualization to {output_path}")
        
        return str(output_path)
    
    def visualize_images(
        self,
        edges_df: pd.DataFrame,
        output_path: str,
        min_similarity: float = 0.85,
        max_edges: Optional[int] = 200,
        **kwargs,
    ) -> str:
        """
        Create and save an image-level visualization.
        
        Args:
            edges_df: DataFrame with image edges
            output_path: Path to save HTML output
            min_similarity: Minimum similarity to include
            max_edges: Maximum number of edges
            **kwargs: Additional arguments for create_image_network()
            
        Returns:
            Path to the saved HTML file
        """
        net = self.create_image_network(
            edges_df,
            min_similarity=min_similarity,
            max_edges=max_edges,
            **kwargs,
        )
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        net.save_graph(str(output_path))
        
        # Inject custom JavaScript for Ctrl+Click to open images
        self._inject_ctrl_click_handler(output_path)
        
        logger.info(f"Saved image visualization to {output_path}")
        
        return str(output_path)
    
    def _inject_ctrl_click_handler(self, html_path: Path) -> None:
        """Inject custom JavaScript for Ctrl+Click to open image URLs."""
        
        custom_js = '''
<script type="text/javascript">
// Custom Ctrl+Click handler for opening image files
document.addEventListener('DOMContentLoaded', function() {
    // Wait for network to be ready
    setTimeout(function() {
        if (typeof network !== 'undefined') {
            network.on('click', function(params) {
                // Check if Ctrl (or Cmd on Mac) is held
                if (params.event.srcEvent.ctrlKey || params.event.srcEvent.metaKey) {
                    if (params.nodes.length > 0) {
                        var nodeId = params.nodes[0];
                        var node = network.body.data.nodes.get(nodeId);
                        if (node && node.url) {
                            window.open(node.url, '_blank');
                        }
                    }
                }
            });
            console.log('Ctrl+Click handler installed. Hold Ctrl/Cmd and click a node to open the image.');
        }
    }, 500);
});
</script>
'''
        
        # Read the HTML file
        with open(html_path, 'r') as f:
            html_content = f.read()
        
        # Insert custom JS before </body>
        html_content = html_content.replace('</body>', custom_js + '\n</body>')
        
        # Write back
        with open(html_path, 'w') as f:
            f.write(html_content)
    
    def visualize_from_file(
        self,
        input_path: str,
        output_path: str,
        **kwargs,
    ) -> str:
        """
        Load edges from file and create visualization.
        
        Args:
            input_path: Path to user edges file (CSV or Parquet)
            output_path: Path to save HTML output
            **kwargs: Additional arguments for visualize()
            
        Returns:
            Path to the saved HTML file
        """
        edges_df = self.load_user_edges(input_path)
        return self.visualize(edges_df, output_path, **kwargs)
