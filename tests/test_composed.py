"""Whole-assembly physics and distribution coverage regressions."""

import numpy as np
import pytest

from effector_geometry import GeneratorConfig, Tool, generate
from effector_geometry.geometry import inside, matrix
from effector_geometry.model import ALL_SHAPES, SHAPES, UNSEEN_SHAPES
from effector_geometry.validation import validate


@pytest.mark.parametrize("shape", ALL_SHAPES)
@pytest.mark.parametrize("seed", [1, 7])
def test_terminals_survive_native_compilation_and_connectivity(shape, seed):
    tool = generate(seed, GeneratorConfig(heads=(shape,)))
    report = validate(tool)
    assert report["max_parent_gap_m"] <= 2e-5
    assert any(
        p.role == f"head:{shape}" or shape == "scoop" and p.role == "head:spoon" for p in tool.parts
    )


def test_support_and_terminal_distribution_is_not_fixed_to_utensils(tmp_path):
    bank = [generate(i) for i in range(96)]
    assert {"direct", "segmented", "curved"} <= {t.topology.split(":")[0] for t in bank}
    assert {"0bends", "1bends", "2bends", "3bends"} <= {t.topology.split(":")[1] for t in bank}
    assert len({t.topology.split(":")[2] for t in bank}) >= 10
    for tool in bank[:5]:
        path = tmp_path / f"{tool.seed}.json"
        tool.save(path)
        assert Tool.load(path).digest == tool.digest == generate(tool.seed).digest


def test_explicit_shape_subset_does_not_include_other_shapes(tmp_path):
    cfg = GeneratorConfig(heads=SHAPES)
    for seed in range(20):
        tool = generate(seed, cfg)
        assert tool.topology.split(":")[-1] in SHAPES
    path = tmp_path / "subset.json"
    tool.save(path)
    assert Tool.load(path).config.heads == SHAPES


@pytest.mark.parametrize("seed", [25, 55, 56])
def test_resamples_when_terminal_is_disconnected(seed):
    tool = generate(seed)
    assert tool.attempt > 0
    assert validate(tool)["max_parent_gap_m"] <= 2e-5


def test_cross_has_real_open_corners_instead_of_a_whole_head_hull():
    from scipy.spatial import ConvexHull

    from effector_geometry.geometry import world_mesh

    tool = generate(7, GeneratorConfig(heads=("cross",)))
    arms = [p for p in tool.parts if p.role == "head:cross"]
    assert len(arms) == 3
    # Secondary arms touch the central box at its two lateral faces, so their
    # volumes can be summed without counting the intersection twice.
    base = arms[0]
    for arm in arms[1:]:
        points = (world_mesh(arm).vertices - np.asarray(base.pos)) @ matrix(base)
        assert np.isclose(np.min(np.abs(points[:, 1])), base.size[1], atol=1e-10)
        assert np.all(points[:, 1] >= base.size[1] - 1e-10) or np.all(
            points[:, 1] <= -base.size[1] + 1e-10
        )
    # Find points inside their common convex hull but outside both solids.
    vertices = np.vstack([world_mesh(p).vertices for p in arms])
    hull = ConvexHull(vertices)
    rng = np.random.default_rng(9)
    points = rng.uniform(vertices.min(0), vertices.max(0), (10000, 3))
    in_hull = (points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0).all(1)
    in_union = np.logical_or.reduce([inside(p, points) for p in arms])
    assert (in_hull & ~in_union).sum() > 100


def test_crosses_vary_arm_angle_and_length():
    values = []
    for seed in range(12):
        tool = generate(seed, GeneratorConfig(heads=("cross",)))
        arms = [p for p in tool.parts if p.role == "head:cross"]
        side = np.asarray(arms[1].vertices)
        # Covariance measures the axis of the clipped oblique arm in its local frame.
        cov = np.cov(side[:, :2].T)
        direction = np.linalg.eigh(cov)[1][:, -1]
        values.append((round(float(abs(direction[0])), 2), round(float(np.ptp(side[:, 1])), 3)))
    assert len({v[0] for v in values}) >= 5
    assert len({v[1] for v in values}) >= 5


@pytest.mark.parametrize("seed", [2, 11, 19])
def test_varied_scoop_has_open_interior_in_mujoco(seed):
    import xml.etree.ElementTree as ET

    import mujoco

    from effector_geometry.mjcf import add_tool, as_xml, model_root, numbers

    tool = generate(seed, GeneratorConfig(heads=("scoop",)))
    shell = [p for p in tool.parts if p.role == "head:spoon"]
    local = np.vstack([p.vertices for p in shell])
    depth = -float(local[:, 1].min()) - tool.config.shell_thickness
    centre = np.array([0.0, -depth * 0.25, local[:, 2].max() / 2])
    position = centre @ matrix(shell[0]).T + shell[0].pos
    root = model_root()
    add_tool(root, tool)
    probe = ET.SubElement(root.find("worldbody"), "body", name="probe", pos=numbers(position))
    ET.SubElement(probe, "geom", name="probe_ball", type="sphere", size=".002")
    model = mujoco.MjModel.from_xml_string(as_xml(root))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe_ball")
    gaps = [
        mujoco.mj_geomDistance(
            model,
            data,
            ball,
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tool_{part.name}"),
            0.2,
            None,
        )
        for part in shell
    ]
    assert min(gaps) > 0


@pytest.mark.parametrize("shape", UNSEEN_SHAPES)
def test_unseen_families_have_disjoint_parts_and_open_concavity(shape):
    from scipy.spatial import ConvexHull

    from effector_geometry.geometry import sample_surface, world_mesh

    tool = generate(5, GeneratorConfig(heads=(shape,)))
    parts = [p for p in tool.parts if p.role == f"head:{shape}"]
    assert len(parts) == 3
    vertices = np.vstack([world_mesh(p).vertices for p in parts])
    hull = ConvexHull(vertices)
    rng = np.random.default_rng(17)
    points = rng.uniform(vertices.min(0), vertices.max(0), (10000, 3))
    in_hull = (points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0).all(1)
    memberships = [inside(p, points) for p in parts]
    # Pairwise disjoint strict interiors ensure no double-counted mass.
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            assert not np.any(memberships[i] & memberships[j])
    in_union = np.logical_or.reduce(memberships)
    assert (in_hull & ~in_union).sum() > 100
    pts, normals, _ = sample_surface(tool, 256, seed=101)
    assert pts.shape == (256, 3)
    assert normals.shape == (256, 3)


def test_forks_have_two_to_four_disjoint_prongs_with_open_gaps():
    from scipy.spatial import ConvexHull

    from effector_geometry.geometry import world_mesh

    counts = set()
    for seed in range(12):
        tool = generate(seed, GeneratorConfig(heads=("fork",)))
        parts = [p for p in tool.parts if p.role == "head:fork"]
        counts.add(len(parts) - 1)  # the crossbar and its prongs
        vertices = np.vstack([world_mesh(p).vertices for p in parts])
        rng = np.random.default_rng(17)
        points = rng.uniform(vertices.min(0), vertices.max(0), (10000, 3))
        hull = ConvexHull(vertices)
        in_hull = (points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0).all(1)
        memberships = [inside(p, points) for p in parts]
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                assert not np.any(memberships[i] & memberships[j])
        # The gaps between prongs are open space inside the head's hull.
        assert (in_hull & ~np.logical_or.reduce(memberships)).sum() > 100
    assert counts == {2, 3, 4}
