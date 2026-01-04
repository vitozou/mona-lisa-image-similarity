"""
Coordination Detection Pipeline Runner

Unified interface for running image similarity pipelines.

Usage:
    python -m pipelines.runner --input input_data/
    python -m pipelines.runner --config pipelines/config/experiments.yaml --experiment direct_pairwise_clip
"""

# Lazy imports to avoid circular import warning when running as module
def __getattr__(name):
    if name in ('PipelineRunner', 'run_experiment', 'run_group'):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'PipelineRunner',
    'run_experiment',
    'run_group',
]
