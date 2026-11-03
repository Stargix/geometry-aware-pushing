"""Invariants for generated assets and their MuJoCo representation."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from effector_geometry import GeneratorConfig, Tool, generate
from effector_geometry.validation import validate


def test_determinism_roundtrip_and_rng_isolation(tmp_path):
    np.random.seed(9)
    expected = np.random.random(3)
    np.random.seed(9)
    tool = generate(42)
    assert tool.to_json() == generate(42).to_json()
    assert np.array_equal(np.random.random(3), expected)
    path = tmp_path / "design.json"
    tool.save(path)
    assert Tool.load(path).to_json() == tool.to_json()
    assert generate(43).digest != tool.digest


def test_attachment_at_nonidentity_pose_preserves_compilation():
    from effector_geometry.mjcf import add_tool, as_xml, model_root

    root = model_root()
    add_tool(root, generate(8), pos=(0.2, -0.1, 0.5), quat=(0, 1, 0, 0))
    m = mujoco.MjModel.from_xml_string(as_xml(root))
    assert m.njnt == 0
    assert m.nbody == 2


@pytest.mark.parametrize("seed", [0, 11, 101, 200])
def test_inspection_scene_compiles_with_same_rigid_geometry(seed):
    from effector_geometry.mjcf import inspection_xml

    tool = generate(seed)
    model = mujoco.MjModel.from_xml_string(inspection_xml(tool))
    assert model.njnt == 0
    assert model.ngeom == len(tool.parts) + 1  # plus floor


@pytest.mark.parametrize(
    "config",
    [
        GeneratorConfig(heads=()),
        GeneratorConfig(segment_length=(-1, 2)),
        GeneratorConfig(density=float("nan")),
    ],
)
def test_invalid_config_fails_early(config):
    with pytest.raises(ValueError):
        generate(0, config)


def test_unreachable_sampling_bounds_raise_instead_of_hanging():
    with pytest.raises(RuntimeError):
        generate(0, GeneratorConfig(max_reach=0.001, max_attempts=2))


def test_disconnected_geometry_is_rejected():
    tool = generate(5, GeneratorConfig(max_segments=1))
    moved = replace(tool.parts[-1], pos=(10.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="Disconnected"):
        validate(replace(tool, parts=tool.parts[:-1] + (moved,)))
