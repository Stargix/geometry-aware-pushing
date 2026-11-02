"""Procedural rigid effectors. SI units; mount frame +Z points out of the flange."""

from .generator import generate
from .model import GeneratorConfig, Part, Tool

__all__ = ["GeneratorConfig", "Part", "Tool", "generate"]

