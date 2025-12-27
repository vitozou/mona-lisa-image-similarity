"""
CLIP image encoder implementation.

Provides CLIPImageEncoder class and ShardManager for storing embeddings.
"""

from .encoder import CLIPImageEncoder
from .shard_manager import ShardManager

__all__ = ['CLIPImageEncoder', 'ShardManager']

