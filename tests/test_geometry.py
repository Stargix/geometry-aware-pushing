"""Geometric invariants and real MuJoCo collision, not screenshot snapshots."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from effector_geometry import GeneratorConfig, Part, Tool
from effector_geometry import generate as generate_current
from effector_geometry.geometry import bounds, inside, matrix, sample_surface
from effector_geometry.mjcf import tool_xml
from effector_geometry.model import SHAPES
from effector_geometry.validation import validate


def generate(seed, config=None):
    """Keep the v0.1 grammar regression suite independently exercisable."""
    return generate_current(seed, replace(config or GeneratorConfig(), mode="legacy"))


@pytest.mark.parametrize("topology", ["chain", "fork", "tree"])
def test_determinism_roundtrip_and_rng_isolation(topology, tmp_path):
    cfg = GeneratorConfig(topology=topology)
    np.random.seed(9)
    expected = np.random.random(3)
    np.random.seed(9)
    a, b = generate(42, cfg), generate(42, cfg)
    assert a.to_json() == b.to_json()
    assert np.array_equal(np.random.random(3), expected)
    path = tmp_path / "tool.json"
    a.save(path)
    assert Tool.load(path).to_json() == a.to_json()
    assert generate(43, cfg).digest != a.digest


@pytest.mark.parametrize("seed", range(60))
def test_random_tools_are_connected_rigid_finite_and_compilable(seed):
    tool = generate(seed)
    report = validate(tool)
    assert report["compound_mass_kg"] > 0
    assert min(report["principal_inertia_kg_m2"]) > 0
    bb = bounds(tool)
    assert bb[1, 2] <= tool.config.max_reach
    assert max(bb[1, :2] - bb[0, :2]) <= tool.config.max_width
    for part in tool.parts:
        r = matrix(part)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(r), 1)


@pytest.mark.parametrize("head", SHAPES)
def test_each_head_type_has_real_native_collision(head):
    tool = generate(4, GeneratorConfig(topology="chain", heads=(head,)))
    validate(tool)
    assert any(p.role == f"head:{head}" for p in tool.parts)


def test_surface_cloud_excludes_internal_seams_and_preserves_metric_scale():
    tool = generate(2, GeneratorConfig(topology="fork"))
    points, normals, labels = sample_surface(tool, 500, seed=7)
    assert points.shape == normals.shape == (500, 3)
    assert labels.shape == (500,)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    for i, part in enumerate(p for p in tool.parts if p.role != "mount"):
        assert not inside(part, points[labels != i]).any()
    assert np.ptp(points[:, 2]) > 0.03  # no unit-sphere rescaling
    repeat, _, _ = sample_surface(tool, 500, seed=7)
    assert np.array_equal(points, repeat)


def test_concave_gap_is_open_to_mujoco_rays():
    # A rigid U built from 3 boxes: its convex hull would incorrectly fill the slot.
    identity = (1.0, 0.0, 0.0, 0.0)
    parts = (
        Part("bridge", None, "shaft", "box", (0, 0, 0.1), identity, (0.07, 0.01, 0.01)),
        Part("left", "bridge", "shaft", "box", (-0.06, 0, 0.2), identity, (0.01, 0.01, 0.1)),
        Part("right", "bridge", "shaft", "box", (0.06, 0, 0.2), identity, (0.01, 0.01, 0.1)),
    )
    tool = Tool(0, "fixture", parts, GeneratorConfig())
    model = mujoco.MjModel.from_xml_string(tool_xml(tool))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geomid = np.array([-1], dtype=np.int32)
    ray = np.array([0.0, 1.0, 0.0])
    gap = mujoco.mj_ray(model, data, np.array([0.0, -0.2, 0.2]), ray, None, 1, -1, geomid)
    tine = mujoco.mj_ray(model, data, np.array([0.06, -0.2, 0.2]), ray, None, 1, -1, geomid)
    assert gap == -1
    assert 0 < tine < 0.3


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
        GeneratorConfig(topology="oops"),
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
    tool = generate(5, GeneratorConfig(topology="chain", max_segments=1))
    moved = replace(tool.parts[-1], pos=(10.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="Disconnected"):
        validate(replace(tool, parts=tool.parts[:-1] + (moved,)))
