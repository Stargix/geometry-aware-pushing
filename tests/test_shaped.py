"""Checks for coherent curved tools and physically open concave shells."""

import itertools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from effector_geometry import GeneratorConfig, Part, Tool, generate
from effector_geometry.geometry import inside, matrix, sample_surface
from effector_geometry.mjcf import add_tool, as_xml, model_root, numbers
from effector_geometry.shaped import bezier, transported_frames
from effector_geometry.validation import validate


@pytest.mark.parametrize("family", ["curved", "spoon", "fork", "paddle"])
@pytest.mark.parametrize("seed", range(4))
def test_coherent_designs_compile_and_are_physically_connected(seed, family):
    tool = generate(seed, GeneratorConfig(family=family))
    result = validate(tool)
    assert result["max_parent_gap_m"] <= 2e-5
    assert len(tool.parts) < 90


def test_parallel_transport_has_no_arbitrary_frame_flips():
    points = bezier(
        np.array([[0, 0, 0], [0, 0, 0.05], [0.04, -0.02, 0.10], [0.06, 0.02, 0.17]]), 15
    )
    frames = transported_frames(points)
    for a, b in itertools.pairwise(frames):
        assert np.dot(a[:, 0], b[:, 0]) > 0.95
        assert np.allclose(a.T @ a, np.eye(3))


def test_spoon_cavity_is_empty_and_small_ball_fits_in_mujoco():
    tool = generate(17, GeneratorConfig(family="spoon"))
    shell = [p for p in tool.parts if p.role == "head:spoon"]
    assert len(shell) == 48
    local_vertices = np.vstack([p.vertices for p in shell])
    depth = -float(local_vertices[:, 1].min()) - tool.config.shell_thickness
    z_center = float(local_vertices[:, 2].max() / 2)
    local_center = np.array([0.0, -depth * 0.25, z_center])
    center = local_center @ matrix(shell[0]).T + shell[0].pos
    assert not any(inside(p, center[None])[0] for p in shell)
    root = model_root()
    add_tool(root, tool)
    world = root.find("worldbody")
    probe = ET.SubElement(world, "body", name="probe", pos=numbers(center))
    ET.SubElement(probe, "geom", name="probe_ball", type="sphere", size=".003")
    model = mujoco.MjModel.from_xml_string(as_xml(root))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe_ball")
    distances = []
    for p in shell:
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tool_{p.name}")
        distances.append(mujoco.mj_geomDistance(model, data, ball, geom, 0.2, None))
    assert min(distances) > 0.001
    # A ray from above must hit the bowl floor, not a hull stretched across the rim.
    ray_origin = np.array([0.0, 0.04, z_center]) @ matrix(shell[0]).T + shell[0].pos
    direction = matrix(shell[0]) @ np.array([0.0, -1.0, 0.0])
    geom_id = np.array([-1], dtype=np.int32)
    probe_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "probe")
    hit = mujoco.mj_ray(model, data, ray_origin, direction, None, 1, probe_body, geom_id)
    assert hit > 0.04 + depth * 0.65


def test_curved_designs_reproduce_and_roundtrip(tmp_path):
    for family in ("curved", "spoon", "fork", "paddle"):
        cfg = GeneratorConfig(family=family)
        a, b = generate(12, cfg), generate(12, cfg)
        assert a.digest == b.digest
        path = tmp_path / f"{family}.json"
        a.save(path)
        assert Tool.load(path).digest == a.digest


def test_surface_sampling_includes_spoon_interior():
    tool = generate(9, GeneratorConfig(family="spoon"))
    points, normals, labels = sample_surface(tool, 300, seed=3)
    assert np.isfinite(points).all()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert len(np.unique(labels)) > 10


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


@pytest.mark.parametrize(
    "bad",
    [
        GeneratorConfig(mode="bad"),
        GeneratorConfig(family="bad"),
        GeneratorConfig(curve_segments=2),
        GeneratorConfig(shell_thickness=0.0),
    ],
)
def test_invalid_shape_settings_fail_early(bad):
    with pytest.raises(ValueError):
        generate(0, bad)
