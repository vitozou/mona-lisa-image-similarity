"""
Visualization module for coordination detection pipelines.

Generates interactive HTML and static PNG/PDF visualizations.

Usage:
    from pipelines.viz import VizGenerator, VizConfig

    generator = VizGenerator(output_dir='output/experiments/exact_hash/')
    generator.generate_all()
"""

from .config import VizConfig
from .generator import VizGenerator

__all__ = [
    'VizConfig',
    'VizGenerator',
]
