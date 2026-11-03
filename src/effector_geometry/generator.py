"""Entry point for reproducible end-effector generation."""

from .composed import generate_composed
from .model import GeneratorConfig, Tool


def generate(seed: int, config: GeneratorConfig | None = None) -> Tool:
    """Sample a bounded tool without modifying the global random state."""
    cfg = config or GeneratorConfig()
    cfg.validate()
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return generate_composed(seed, cfg)
