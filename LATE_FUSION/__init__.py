"""
M2: Late Fusion Pipeline

Multimodal coordination detection using late fusion of image and text similarity scores.
Unlike Early Fusion (M1), this pipeline keeps modalities separate until the score
combination stage, allowing independent thresholds and natural handling of missing modalities.
"""

__version__ = "0.1.0"
__pipeline__ = "m2_late_fusion"
