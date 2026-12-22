"""Dendritic recurrent networks with local learning."""

from .config import Config, preset
from .model import infer, init, step

__all__ = ["Config", "preset", "init", "step", "infer"]
