"""Check protocol v11: the object probes push another object than the training disk.

The start-check tests need MuJoCo Menagerie's ``panda_nohand.xml`` (``PANDA_XML``);
the environment test also needs mjlab (both are there on UCloud).
"""

import importlib.util
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from effector_geometry.mjlab_scene import DISK, OBJECT_HALF_HEIGHT, disk_spec
from effector_geometry.probes import OBJECT_GROUPS, OBJECT_PROBES, OBJECTS, PROBES, probe_object

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def panda_xml():
    path = os.environ.get("PANDA_XML")
    if not path or not Path(path).is_file():
        pytest.skip("Set PANDA_XML to MuJoCo Menagerie's panda_nohand.xml")
    return Path(path)


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def settle(obj, steps=400):
    """Compile the object on a default-friction plane (as mjlab's), drop it, and step."""
    spec = disk_spec(obj)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[2] = OBJECT_HALF_HEIGHT + 1e-4
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return model, data


def test_object_probes_are_registered_and_grouped():
    from effector_geometry.protocol import OBJECT_PROBE_NAMES

    assert OBJECT_PROBES == OBJECT_PROBE_NAMES
    assert all(p in PROBES for p in OBJECT_PROBES)
    grouped = [p for members in OBJECT_GROUPS.values() for p in members]
    assert sorted(grouped) == sorted(OBJECT_PROBES)
    assert probe_object("object_square") is OBJECTS["object_square"]
    assert probe_object(None) is None and probe_object("memory_reset") is None


def test_the_default_object_is_the_training_disk():
    model = disk_spec().compile()
    geom = model.geom("disk_geom")
    assert geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert geom.size[:2] == pytest.approx([0.03, 0.015])
    assert model.body_mass[1] == pytest.approx(0.1)
    assert geom.friction == pytest.approx([0.6, 0.005, 0.0001])
    assert geom.priority[0] == 0
    assert DISK.extent() == (0.03, 0.03)


def test_each_probe_changes_one_property_and_the_shapes_keep_the_area():
    area = np.pi * DISK.size[0] ** 2
    for name in OBJECT_GROUPS["shape"]:
        obj = OBJECTS[name]
        assert (obj.mass, obj.friction) == (DISK.mass, DISK.friction)
        if obj.shape == "box":
            footprint = 4 * obj.size[0] * obj.size[1]
        else:  # hexagon
            footprint = 3 * np.sqrt(3) / 2 * obj.size[0] ** 2
        assert footprint == pytest.approx(area, rel=1e-6)
    for name in OBJECT_GROUPS["size"]:
        assert OBJECTS[name].shape == "cylinder" and OBJECTS[name].mass == DISK.mass
    for name in OBJECT_GROUPS["physics"]:
        assert OBJECTS[name].shape == "cylinder" and OBJECTS[name].size == DISK.size
    assert OBJECTS["object_rectangle"].extent()[0] == pytest.approx(
        2 * OBJECTS["object_rectangle"].extent()[1]
    )


@pytest.mark.parametrize("name", OBJECT_PROBES)
def test_every_object_rests_flat_with_its_mass_and_friction(name):
    obj = OBJECTS[name]
    model, data = settle(obj)
    assert model.body_mass[1] == pytest.approx(obj.mass)
    assert data.qpos[2] == pytest.approx(OBJECT_HALF_HEIGHT, abs=1e-3)
    up = np.zeros(3)
    mujoco.mju_rotVecQuat(up, np.array([0.0, 0.0, 1.0]), data.qpos[3:7])
    assert up[2] > 0.999  # the success rule's upright check needs > 0.95
    geom = model.geom("disk_geom")
    if obj.friction is None:
        assert geom.priority[0] == 0 and geom.friction[0] == pytest.approx(0.6)
    else:  # its friction applies to every contact, floor and tool
        assert geom.priority[0] == 1 and geom.friction[0] == pytest.approx(obj.friction)


def test_friction_probes_change_how_far_a_pushed_object_slides():
    """With priority, the object's own friction decides its contact with the floor."""
    slides = {}
    for name in ("object_slippery", "object_grippy"):
        model, data = settle(OBJECTS[name], steps=100)
        data.qvel[0] = 0.3
        for _ in range(100):
            mujoco.mj_step(model, data)
        slides[name] = data.qpos[0]
    assert slides["object_slippery"] > slides["object_grippy"]


def test_larger_objects_widen_the_start_check():
    from effector_geometry.mjlab_scene import mesh_parts, start_posture, validate_start
    from effector_geometry.protocol import protocol_tool

    xml = panda_xml()
    tool = mesh_parts(protocol_tool(600))  # starts close to the disk's reset region
    posture = start_posture(xml, tool)
    validate_start(xml, tool, posture)  # fine with the disk and the smaller objects
    validate_start(xml, tool, posture, OBJECTS["object_square"])
    validate_start(xml, tool, posture, OBJECTS["object_disk_small"])
    with pytest.raises(ValueError):
        validate_start(xml, tool, posture, OBJECTS["object_disk_large"])


def test_pushed_object_runs_in_the_environment():
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry import generate
    from effector_geometry.pushing_task import pushing_cfg

    tool = generate(15)
    plain = ManagerBasedRlEnv(pushing_cfg(panda_xml(), num_envs=2, tool=tool, task="path"),
                              device="cpu")  # fmt: skip
    dim = plain.reset()[0]["actor"].shape[-1]
    plain.close()
    cfg = pushing_cfg(panda_xml(), num_envs=2, tool=tool, task="path",
                      pushed_object=OBJECTS["object_hexagon"])  # fmt: skip
    env = ManagerBasedRlEnv(cfg, device="cpu")
    obs, _ = env.reset()
    assert obs["actor"].shape[-1] == dim  # the policy sees the same layout
    mj = env.sim.mj_model
    geoms = [mj.geom(i) for i in range(mj.ngeom) if mj.geom(i).name.endswith("disk_geom")]
    assert len(geoms) == 1 and geoms[0].type[0] == mujoco.mjtGeom.mjGEOM_MESH
    import torch

    for _ in range(5):
        obs, *_ = env.step(torch.zeros(2, 6))
    assert torch.isfinite(obs["actor"]).all()
    env.close()


def test_analysis_pairs_each_probe_with_the_normal_evaluation(tmp_path):
    analysis = load("analyze_object_probe")
    from effector_geometry.protocol import OBJECT_ARMS, OBJECT_EVAL_TOOLS

    def entry(values):
        return {"seeds": [1, 2, 3], "straight": {"success_per_seed": values},
                "curve": {"success_per_seed": values}}  # fmt: skip

    groups = {}
    for arm, prefix in OBJECT_ARMS.items():
        drop = 0.3 if arm == "pointnet64_xyz" else 0.1
        for tool in OBJECT_EVAL_TOOLS:
            groups[f"{prefix}_abc123 model_999 on tool{tool}"] = entry([0.8, 0.9, 1.0])
            for probe in OBJECT_PROBES:
                if probe == "object_disk_large" and tool == 600:
                    continue  # not evaluated: its start would touch the object
                values = [v - drop for v in (0.8, 0.9, 1.0)]
                groups[f"{prefix}_abc123 model_999 probe-{probe} on tool{tool}"] = entry(values)
    groups["path_limit_cs0.5_lstm_ent0.002_tools64_abc123 model_999 on tool200"] = entry([0, 0, 0])
    summary = tmp_path / "summary.json"
    import json

    summary.write_text(json.dumps({"groups": groups}))
    data = analysis.collect(groups, OBJECT_ARMS, OBJECT_PROBES)
    assert set(data) == set(OBJECT_ARMS)  # the 64-tool run is not an arm
    tools, seeds, normal, probed = analysis.probe_change(
        data["memory"], "object_disk_large", OBJECT_EVAL_TOOLS)  # fmt: skip
    assert 600 not in tools and len(tools) == 47 and seeds == [1, 2, 3]
    assert probed - normal == pytest.approx([-0.1] * 3)
    sys.argv = ["analyze_object_probe.py", str(summary), "--out", str(tmp_path / "out.json")]
    analysis.main()
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["changes"]["memory"]["object_disk_large"]["left_out"] == [600]
    assert report["groups"]["pointnet64_xyz"]["shape"]["difference"] == pytest.approx(-0.3)
    assert report["memory"]["group shape"]["difference"] == pytest.approx(0.2)
