"""Procedural rigid effectors. SI units; mount frame +Z points out of the flange."""

from .generator import generate
from .model import (
    ALL_SHAPES,
    COMPOSED_SHAPES,
    CONFIRMATION_SHAPES,
    TRAIN_SHAPES,
    UNSEEN_SHAPES,
    GeneratorConfig,
    Part,
    Tool,
)

__all__ = [
    "ALL_SHAPES",
    "COMPOSED_SHAPES",
    "CONFIRMATION_SHAPES",
    "GeneratorConfig",
    "Part",
    "TRAIN_SHAPES",
    "Tool",
    "UNSEEN_SHAPES",
    "generate",
]
