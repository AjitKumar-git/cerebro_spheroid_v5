"""
CerebroSpheroid V5: Training Engines
====================================

Authoritative training pipelines for CerebroSpheroid V5:

1. `train_v5_tpu_jax.py`:
   - Pure JAX high-throughput pretraining engine optimized for Google Cloud TPU v5e/v5-lite.
   - 100% loss-bearing contiguous pretrain streamer with 4-stage SmolLM2 developmental curriculum.
   - SCMER (Selective Cosine-Margin Embedding Regularization) with Polar Order-5 Newton-Schulz iterations.
   - Zero-pause async checkpoint dispatch (bare BF16 cloud sync + full local optimizer state).
   - Dynamic website token vault resolution without manual environment secrets.

2. `train_v5_sft.py`:
   - Cognitive reasoning and specialized tri-head supervised fine-tuning.
   - Aligns thinking deliberation (<think>...</think>), deterministic tool calling (<tool_call>...),
     and conversational responses.
   - Integrates grounded database tools and dynamic length scaling.

3. `auto_tune_tpu.py`:
   - Automated hardware detection, VRAM maximization, and remat ladder tuning.
"""

import importlib
from typing import Any

_EXPORTS = {
    "train_tpu_main": ("train_v5_tpu_jax", "main"),
    "run_tpu_training": ("train_v5_tpu_jax", "run_training"),
    "parse_tpu_args": ("train_v5_tpu_jax", "parse_args"),
    "build_tpu_data_stream": ("train_v5_tpu_jax", "build_data_stream"),
    "train_sft_main": ("train_v5_sft", "main"),
    "parse_sft_args": ("train_v5_sft", "parse_sft_args"),
    "run_sft_training": ("train_v5_sft", "run_sft_training"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """PEP 562 lazy loader to avoid pulling heavy JAX/PyTorch backends on lightweight training tools."""
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(f".{mod_name}", __name__)
        attr = getattr(mod, attr_name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(__all__))
