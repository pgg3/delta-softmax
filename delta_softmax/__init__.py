"""Official clean-room Apache-2.0 package for Delta-Softmax Attention."""

from typing import TYPE_CHECKING

from delta_softmax.operator import (
    DeltaSoftmaxAttention,
    DeltaSoftmaxCache,
    SphericalCapEraseKernel,
    rectified_write_gate,
    stiefel_polar_project,
)

if TYPE_CHECKING:
    from delta_softmax.qwen35 import (
        DeltaSoftmaxQwen35Attention,
        PartialSurvivalRotaryEmbedding,
        Qwen35DeltaSoftmaxConfig,
        Qwen35DeltaSoftmaxForCausalLM,
        SharedPhysicalBlockPool,
        SphericalCapSidecar,
        StaticLayerPoolView,
        compute_streaming_positions,
    )

__version__ = "0.1.0"

_QWEN35_EXPORTS = {
    "DeltaSoftmaxQwen35Attention",
    "PartialSurvivalRotaryEmbedding",
    "Qwen35DeltaSoftmaxConfig",
    "Qwen35DeltaSoftmaxForCausalLM",
    "SharedPhysicalBlockPool",
    "SphericalCapSidecar",
    "StaticLayerPoolView",
    "compute_streaming_positions",
}

__all__ = [
    "DeltaSoftmaxAttention",
    "DeltaSoftmaxCache",
    "DeltaSoftmaxQwen35Attention",
    "PartialSurvivalRotaryEmbedding",
    "Qwen35DeltaSoftmaxConfig",
    "Qwen35DeltaSoftmaxForCausalLM",
    "SharedPhysicalBlockPool",
    "SphericalCapEraseKernel",
    "SphericalCapSidecar",
    "StaticLayerPoolView",
    "compute_streaming_positions",
    "rectified_write_gate",
    "stiefel_polar_project",
]


def __getattr__(name: str):
    if name in _QWEN35_EXPORTS:
        import importlib

        mod = importlib.import_module("delta_softmax.qwen35")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
