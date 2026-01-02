#!/usr/bin/env python
"""
CLI for user similarity graph visualization.

Usage:
    # User-level graph
    python -m visualization.cli --input user_edges.parquet --output graph.html
    
    # Image-level graph with file paths
    python -m visualization.cli --mode images \
        --input image_edges.parquet \
        --embeddings-dir output/embeddings/image/CLIP_test \
        --output image_graph.html
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from visualization.graph_visualizer import GraphVisualizer


def main():
    parser = argparse.ArgumentParser(
        description="Visualize user similarity graphs as interactive HTML",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Mode selection
    parser.add_argument(
        '--mode', '-m',
        type=str,
        default='users',
        choices=['users', 'images'],
        help="Visualization mode: 'users' for user-level, 'images' for image-level"
    )
    
    # Input/output
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help="Input file path (CSV or Parquet with edges)"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default="output/visualization/user_graph.html",
        help="Output HTML file path"
    )
    parser.add_argument(
        '--embeddings-dir', '-e',
        type=str,
        default=None,
        help="Embeddings directory with metadata (for image mode to get file paths)"
    )
    
    # Filtering
    parser.add_argument(
        '--min-weight',
        type=float,
        default=0.0,
        help="Minimum edge weight/similarity to include"
    )
    parser.add_argument(
        '--max-edges',
        type=int,
        default=None,
        help="Maximum number of edges to display"
    )
    
    # Node appearance
    parser.add_argument(
        '--node-size',
        type=int,
        default=10,
        help="Base node size in pixels"
    )
    parser.add_argument(
        '--node-size-scale',
        type=float,
        default=2.0,
        help="Scale factor for degree-based node sizing"
    )
    parser.add_argument(
        '--node-size-by',
        type=str,
        default='degree',
        choices=['degree', 'uniform'],
        help="How to size nodes"
    )
    
    # Appearance
    parser.add_argument(
        '--height',
        type=str,
        default="800px",
        help="Graph height (CSS value)"
    )
    parser.add_argument(
        '--width',
        type=str,
        default="100%",
        help="Graph width (CSS value)"
    )
    parser.add_argument(
        '--bgcolor',
        type=str,
        default="#222222",
        help="Background color"
    )
    parser.add_argument(
        '--edge-scale',
        type=float,
        default=5.0,
        help="Edge width scale factor"
    )
    
    # Physics
    parser.add_argument(
        '--no-physics',
        action='store_true',
        help="Disable physics simulation"
    )
    parser.add_argument(
        '--layout',
        type=str,
        default="forceAtlas2Based",
        choices=["forceAtlas2Based", "barnesHut", "repulsion"],
        help="Physics layout algorithm"
    )
    
    # Logging
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create visualizer
    visualizer = GraphVisualizer(
        height=args.height,
        width=args.width,
        bgcolor=args.bgcolor,
    )
    
    if args.mode == 'images':
        # Image-level visualization
        if args.embeddings_dir:
            edges_df = visualizer.load_image_edges_with_paths(
                args.input,
                args.embeddings_dir,
            )
        else:
            edges_df = visualizer.load_user_edges(args.input)
        
        output_path = visualizer.visualize_images(
            edges_df,
            output_path=args.output,
            min_similarity=args.min_weight,
            max_edges=args.max_edges,
            node_size=args.node_size,
            edge_width_scale=args.edge_scale,
            physics_enabled=not args.no_physics,
        )
    else:
        # User-level visualization
        output_path = visualizer.visualize_from_file(
            input_path=args.input,
            output_path=args.output,
            min_weight=args.min_weight,
            max_edges=args.max_edges,
            node_size=args.node_size,
            node_size_by=args.node_size_by,
            node_size_scale=args.node_size_scale,
            edge_width_scale=args.edge_scale,
            physics_enabled=not args.no_physics,
            layout_algorithm=args.layout,
        )
    
    print(f"\n✓ Visualization saved to: {output_path}")
    print(f"  Open in browser to view interactive graph")


if __name__ == "__main__":
    main()
