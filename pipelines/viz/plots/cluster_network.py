"""
Visualize cluster similarity network using super embeddings.

Creates an interactive network where:
- Nodes = clusters (showing representative images)
- Edges = similarity between clusters
"""

import base64
import colorsys
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ClusterNetworkVisualizer:
    """
    Creates cluster similarity network visualizations.

    Nodes represent clusters with sample images, edges show similarity
    between cluster centroids (super embeddings).
    """

    def __init__(
        self,
        max_nodes: int = 200,
        max_edges: int = 500,
        images_per_node: int = 3,
        thumbnail_size: tuple = (60, 60),
        gallery_thumbnail_size: tuple = (200, 200),
        topic_labels: Optional[Dict[int, str]] = None
    ):
        """
        Initialize cluster network visualizer.

        Args:
            max_nodes: Maximum number of cluster nodes to show
            max_edges: Maximum number of edges to show
            images_per_node: Number of representative images per cluster
            thumbnail_size: Size of image thumbnails (width, height)
            gallery_thumbnail_size: Size of thumbnails in click gallery
            topic_labels: Optional dict mapping cluster_id to topic name
        """
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.images_per_node = images_per_node
        self.thumbnail_size = thumbnail_size
        self.gallery_thumbnail_size = gallery_thumbnail_size
        self.topic_labels = topic_labels or {}

    def plot(
        self,
        centroid_metadata: pd.DataFrame,
        cluster_edges: pd.DataFrame,
        embeddings_metadata: pd.DataFrame,
        image_base_dir: Path,
        output_path: Path,
        format: str = 'html',
        title: Optional[str] = None
    ) -> Path:
        """
        Generate cluster similarity network visualization.

        Args:
            centroid_metadata: DataFrame with cluster_id, cluster_size, representative_image_ids
            cluster_edges: DataFrame with cluster_a, cluster_b, similarity
            embeddings_metadata: DataFrame with media_id and image_path
            image_base_dir: Base directory for images
            output_path: Output file path (without extension)
            format: 'html' or 'png'
            title: Chart title

        Returns:
            Path to generated file
        """
        output_path = Path(output_path)

        # Filter to max nodes/edges
        if len(centroid_metadata) > self.max_nodes:
            # Keep largest clusters
            centroid_metadata = centroid_metadata.nlargest(self.max_nodes, 'cluster_size')
            valid_clusters = set(centroid_metadata['cluster_id'])
            cluster_edges = cluster_edges[
                cluster_edges['cluster_a'].isin(valid_clusters) &
                cluster_edges['cluster_b'].isin(valid_clusters)
            ]

        if len(cluster_edges) > self.max_edges:
            cluster_edges = cluster_edges.nlargest(self.max_edges, 'similarity')

        logger.info(f"Visualizing {len(centroid_metadata)} clusters with {len(cluster_edges)} edges")

        if format == 'html':
            return self._plot_interactive(
                centroid_metadata, cluster_edges, embeddings_metadata,
                image_base_dir, output_path, title
            )
        else:
            return self._plot_static(
                centroid_metadata, cluster_edges,
                output_path, format, title
            )

    def _get_cluster_color(self, cluster_id: int, n_clusters: int) -> str:
        """Generate distinct color for each cluster."""
        hue = (cluster_id * 0.618033988749895) % 1.0
        rgb = colorsys.hsv_to_rgb(hue, 0.7, 0.9)
        return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255))

    def _resolve_image_path(self, image_path: str, image_base_dir: Path) -> Optional[Path]:
        """Resolve image path trying different combinations."""
        paths_to_try = [
            Path(image_path),  # Absolute path
            image_base_dir / image_path,
            image_base_dir / 'images' / image_path,
            image_base_dir / 'images' / 'test_images' / Path(image_path).name,
        ]

        for p in paths_to_try:
            if p.exists():
                return p
        return None

    def _get_thumbnail_base64(self, image_path: str, image_base_dir: Path, size: tuple = None) -> Optional[str]:
        """Create base64 encoded thumbnail."""
        try:
            from PIL import Image

            path = self._resolve_image_path(image_path, image_base_dir)
            if path is None:
                return None

            img = Image.open(path)
            thumb_size = size or self.thumbnail_size
            img.thumbnail(thumb_size, Image.Resampling.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode()
        except Exception as e:
            return None

    def _plot_interactive(
        self,
        centroid_metadata: pd.DataFrame,
        cluster_edges: pd.DataFrame,
        embeddings_metadata: pd.DataFrame,
        image_base_dir: Path,
        output_path: Path,
        title: Optional[str]
    ) -> Path:
        """Generate interactive HTML network using pyvis."""
        try:
            from pyvis.network import Network
        except ImportError:
            logger.warning("pyvis not installed, falling back to static plot")
            return self._plot_static(centroid_metadata, cluster_edges, output_path, 'png', title)

        # Create id to path mapping
        id_to_path = dict(zip(embeddings_metadata['media_id'], embeddings_metadata['image_path']))

        # Create network
        net = Network(
            height='900px',
            width='100%',
            bgcolor='#1a1a2e',
            font_color='white',
            notebook=False,
            cdn_resources='remote'
        )

        # Physics configuration
        net.barnes_hut(
            gravity=-5000,
            central_gravity=0.3,
            spring_length=200,
            spring_strength=0.01
        )

        n_clusters = len(centroid_metadata)
        max_size = centroid_metadata['cluster_size'].max()

        # Store gallery data for click functionality
        cluster_gallery_data = {}

        # Add nodes
        for _, row in centroid_metadata.iterrows():
            cluster_id = row['cluster_id']
            cluster_size = row['cluster_size']

            # Get representative images
            rep_images = row.get('representative_image_ids', [])
            if isinstance(rep_images, str):
                import ast
                try:
                    rep_images = ast.literal_eval(rep_images)
                except:
                    rep_images = []
            elif hasattr(rep_images, 'tolist'):
                rep_images = rep_images.tolist()

            if not isinstance(rep_images, list):
                rep_images = list(rep_images) if rep_images is not None else []

            # Get sample users
            sample_users = row.get('sample_users', [])
            if isinstance(sample_users, str):
                import ast
                try:
                    sample_users = ast.literal_eval(sample_users)
                except:
                    sample_users = []
            elif hasattr(sample_users, 'tolist'):
                sample_users = sample_users.tolist()

            if not isinstance(sample_users, list):
                sample_users = list(sample_users) if sample_users is not None else []

            user_count = row.get('user_count', len(sample_users) if sample_users else 0)

            # Get topic label if available
            topic_label = self.topic_labels.get(int(cluster_id), f"Cluster {cluster_id}")

            # Build tooltip with images
            tooltip_parts = [
                f"<div style='font-family: Arial; padding: 10px; max-width: 350px;'>",
                f"<h3 style='margin: 0 0 10px 0;'>{topic_label}</h3>",
                f"<p style='margin: 5px 0;'><b>Images:</b> {cluster_size}</p>",
                f"<p style='margin: 5px 0;'><b>Users:</b> {user_count}</p>",
                f"<p style='margin: 5px 0; color: #88f;'><i>Click to view images</i></p>",
            ]

            if sample_users and len(sample_users) > 0:
                users_str = ', '.join(str(u)[:20] for u in sample_users[:3])
                tooltip_parts.append(f"<p style='margin: 5px 0;'><b>Sample:</b> {users_str}</p>")

            # Add representative images (small thumbnails for hover)
            gallery_images = []
            if rep_images and len(rep_images) > 0:
                tooltip_parts.append("<div style='display: flex; gap: 5px; margin-top: 10px;'>")
                for img_id in rep_images[:self.images_per_node]:
                    img_path = id_to_path.get(img_id)
                    if img_path:
                        thumb = self._get_thumbnail_base64(img_path, image_base_dir)
                        if thumb:
                            tooltip_parts.append(
                                f"<img src='data:image/png;base64,{thumb}' "
                                f"style='width: {self.thumbnail_size[0]}px; "
                                f"border-radius: 4px;'/>"
                            )
                        # Get larger version for gallery
                        large_thumb = self._get_thumbnail_base64(
                            img_path, image_base_dir, self.gallery_thumbnail_size
                        )
                        if large_thumb:
                            gallery_images.append(large_thumb)
                tooltip_parts.append("</div>")

            tooltip_parts.append("</div>")
            tooltip = ''.join(tooltip_parts)

            # Store gallery data
            cluster_gallery_data[int(cluster_id)] = {
                'label': topic_label,
                'size': cluster_size,
                'users': user_count,
                'images': gallery_images
            }

            # Node size based on cluster size
            node_size = 15 + 35 * (cluster_size / max_size)
            color = self._get_cluster_color(cluster_id, n_clusters)

            # Create node label with topic name
            if int(cluster_id) in self.topic_labels:
                node_label = f"{self.topic_labels[int(cluster_id)]}\n({cluster_size})"
            else:
                node_label = f"C{cluster_id}\n({cluster_size} imgs)"

            net.add_node(
                int(cluster_id),
                label=node_label,
                title=tooltip,
                size=node_size,
                color=color,
                borderWidth=2,
                borderWidthSelected=4,
                font={'size': 12, 'color': 'white', 'face': 'arial'}
            )

        # Add edges
        max_sim = cluster_edges['similarity'].max() if len(cluster_edges) > 0 else 1

        for _, row in cluster_edges.iterrows():
            similarity = row['similarity']

            # Edge width based on similarity
            width = 1 + 5 * (similarity / max_sim)

            # Edge color: gradient from light to dark based on similarity
            intensity = int(100 + 155 * (similarity / max_sim))
            edge_color = f'rgba({intensity}, {intensity}, 255, 0.6)'

            net.add_edge(
                int(row['cluster_a']),
                int(row['cluster_b']),
                value=similarity,
                title=f"Similarity: {similarity:.3f}",
                width=width,
                color=edge_color
            )

        # Save initial graph
        output_file = output_path.with_suffix('.html')
        net.save_graph(str(output_file))

        # Add custom JavaScript for click-to-view gallery
        self._inject_gallery_js(output_file, cluster_gallery_data)

        logger.info(f"Saved interactive cluster network to {output_file}")
        return output_file

    def _inject_gallery_js(self, html_file: Path, gallery_data: Dict) -> None:
        """Inject custom JavaScript for image gallery on click."""
        import json

        # Read the generated HTML
        with open(html_file, 'r') as f:
            html_content = f.read()

        # Create gallery data JSON
        gallery_json = json.dumps(gallery_data)

        # Custom CSS and JavaScript for gallery modal
        custom_code = f'''
<style>
.gallery-modal {{
    display: none;
    position: fixed;
    z-index: 9999;
    left: 0;
    top: 0;
    width: 100%;
    height: 100%;
    background-color: rgba(0,0,0,0.9);
    overflow: auto;
}}
.gallery-content {{
    margin: 2% auto;
    padding: 20px;
    width: 90%;
    max-width: 1200px;
}}
.gallery-header {{
    color: white;
    font-family: Arial, sans-serif;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}}
.gallery-header h2 {{
    margin: 0;
}}
.gallery-close {{
    color: white;
    font-size: 35px;
    font-weight: bold;
    cursor: pointer;
    padding: 0 10px;
}}
.gallery-close:hover {{
    color: #ff6666;
}}
.gallery-stats {{
    color: #aaa;
    font-size: 14px;
}}
.gallery-images {{
    display: flex;
    flex-wrap: wrap;
    gap: 15px;
    justify-content: center;
}}
.gallery-images img {{
    border-radius: 8px;
    box-shadow: 0 4px 8px rgba(0,0,0,0.3);
    cursor: pointer;
    transition: transform 0.2s;
}}
.gallery-images img:hover {{
    transform: scale(1.05);
}}
.gallery-instructions {{
    color: #888;
    text-align: center;
    margin-top: 20px;
    font-family: Arial, sans-serif;
}}
</style>

<div id="galleryModal" class="gallery-modal" onclick="if(event.target===this)closeGallery()">
    <div class="gallery-content">
        <div class="gallery-header">
            <div>
                <h2 id="galleryTitle">Cluster</h2>
                <p class="gallery-stats" id="galleryStats"></p>
            </div>
            <span class="gallery-close" onclick="closeGallery()">&times;</span>
        </div>
        <div class="gallery-images" id="galleryImages"></div>
        <p class="gallery-instructions">Click outside or press ESC to close</p>
    </div>
</div>

<script>
var clusterGalleryData = {gallery_json};

function showGallery(clusterId) {{
    var data = clusterGalleryData[clusterId];
    if (!data) return;

    document.getElementById('galleryTitle').textContent = data.label;
    document.getElementById('galleryStats').textContent = data.size + ' images from ' + data.users + ' users';

    var imagesDiv = document.getElementById('galleryImages');
    imagesDiv.innerHTML = '';

    if (data.images && data.images.length > 0) {{
        data.images.forEach(function(imgBase64) {{
            var img = document.createElement('img');
            img.src = 'data:image/png;base64,' + imgBase64;
            img.style.maxHeight = '250px';
            img.onclick = function() {{
                window.open(img.src, '_blank');
            }};
            imagesDiv.appendChild(img);
        }});
    }} else {{
        imagesDiv.innerHTML = '<p style="color: #888;">No images available for this cluster</p>';
    }}

    document.getElementById('galleryModal').style.display = 'block';
}}

function closeGallery() {{
    document.getElementById('galleryModal').style.display = 'none';
}}

document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape') closeGallery();
}});

// Hook into vis.js network click event
setTimeout(function() {{
    if (typeof network !== 'undefined') {{
        network.on('click', function(params) {{
            if (params.nodes.length > 0) {{
                var nodeId = params.nodes[0];
                showGallery(nodeId);
            }}
        }});
    }}
}}, 1000);
</script>
'''

        # Inject before closing body tag
        html_content = html_content.replace('</body>', custom_code + '</body>')

        # Write back
        with open(html_file, 'w') as f:
            f.write(html_content)

    def _plot_static(
        self,
        centroid_metadata: pd.DataFrame,
        cluster_edges: pd.DataFrame,
        output_path: Path,
        format: str,
        title: Optional[str]
    ) -> Path:
        """Generate static matplotlib network plot."""
        import matplotlib.pyplot as plt
        import networkx as nx

        # Build graph
        G = nx.Graph()

        # Add nodes
        for _, row in centroid_metadata.iterrows():
            G.add_node(row['cluster_id'], size=row['cluster_size'])

        # Add edges
        for _, row in cluster_edges.iterrows():
            G.add_edge(row['cluster_a'], row['cluster_b'], weight=row['similarity'])

        if len(G.nodes()) == 0:
            logger.warning("No nodes to plot")
            return output_path

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 12))

        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # Node sizes
        sizes = [G.nodes[n].get('size', 10) * 10 for n in G.nodes()]

        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_size=sizes,
            node_color=[self._get_cluster_color(n, len(G.nodes())) for n in G.nodes()],
            alpha=0.8
        )

        # Draw edges with varying width
        if len(G.edges()) > 0:
            weights = [G.edges[e]['weight'] for e in G.edges()]
            max_weight = max(weights)
            widths = [1 + 3 * (w / max_weight) for w in weights]

            nx.draw_networkx_edges(
                G, pos, ax=ax,
                width=widths,
                alpha=0.5,
                edge_color='#6699cc'
            )

        # Labels
        nx.draw_networkx_labels(
            G, pos, ax=ax,
            font_size=8,
            font_color='black'
        )

        ax.set_title(
            title or f"Cluster Similarity Network ({len(G.nodes())} clusters, {len(G.edges())} edges)",
            fontsize=14,
            fontweight='bold'
        )
        ax.axis('off')

        # Save
        output_file = output_path.with_suffix(f'.{format}')
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        logger.info(f"Saved static cluster network to {output_file}")
        return output_file
