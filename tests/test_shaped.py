"""Surface sampling for touching components."""

import numpy as np

from effector_geometry import GeneratorConfig, Part, Tool
from effector_geometry.geometry import sample_surface


def test_surface_sampler_removes_shared_internal_endcaps():
    identity = (1.0, 0.0, 0.0, 0.0)
    parts = (
        Part("a", None, "shaft", "box", (0, 0, 0.01), identity, (0.01, 0.01, 0.01)),
        Part("b", "a", "shaft", "box", (0, 0, 0.03), identity, (0.01, 0.01, 0.01)),
    )
    tool = Tool(0, "fixture", parts, GeneratorConfig())
    points, _, _ = sample_surface(tool, 1000, seed=13)
    internal = (np.abs(points[:, 2] - 0.02) < 1e-8) & (np.abs(points[:, :2]) < 0.009).all(axis=1)
    assert not internal.any()
