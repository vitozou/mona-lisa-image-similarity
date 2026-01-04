# CLIP encoder module
from .encoder import CLIPImageEncoder
from .shard_manager import ShardManager

__all__ = ['CLIPImageEncoder', 'ShardManager']
