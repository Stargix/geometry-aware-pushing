"""Check the tool shape descriptors used to analyse per-tool results."""

import os
from pathlib import Path

import mujoco
import pytest

from effector_geometry import generate
from effector_geometry.descriptors import tool_descriptors
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.panda import panda_model


def test_descriptors_of_the_baseline_sphere_tool():
    # Tool 15: a straight support with a 3.6 cm sphere head, on the mount axis.
    d = tool_descriptors(generate(15))
    assert (d["route"], d["bends"], d["head"], d["parts"]) == ("segmented", 0, "sphere", 2)
    assert d["length"] == pytest.approx(0.134, abs=0.002)
    assert d["lever_arm"] == pytest.approx(0.036, abs=0.002)
    assert d["tip_offset"] < 0.005
    assert 0.0 < d["tip_width"] < 2 * 0.0363


def test_descriptor_mass_matches_the_simulated_tool():
    path = os.environ.get("PANDA_XML")
    if not path or not Path(path).is_file():
        pytest.skip("Set PANDA_XML to MuJoCo Menagerie's panda_nohand.xml")
    for seed in (15, 104):
        model = panda_model(Path(path), mesh_parts(generate(seed)))
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")
        assert tool_descriptors(generate(seed))["mass"] == pytest.approx(
            model.body_mass[body], abs=0.0005
        )
