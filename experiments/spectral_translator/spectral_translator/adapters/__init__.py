"""Modality adapters wrapping the shared spectral engine."""

from .base import BaseAdapter
from .bytes import BytesAdapter
from .image import Patch2DAdapter
from .json_adapter import StructuredJSONAdapter
from .signal import Signal1DAdapter
from .tensor import TensorAdapter
from .text import TextUTF8Adapter

__all__ = [
    "BaseAdapter",
    "BytesAdapter",
    "Patch2DAdapter",
    "Signal1DAdapter",
    "StructuredJSONAdapter",
    "TensorAdapter",
    "TextUTF8Adapter",
]
