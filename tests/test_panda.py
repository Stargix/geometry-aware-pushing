"""Checks for mounting the tool and compiling a free-object scene."""

import mujoco
import pytest

from effector_geometry import generate
from effector_geometry.mjlab_scene import disk_spec, panda_spec, validate_start
from effector_geometry.panda import panda_model


def test_tool_is_mounted_to_attachment_and_disk_is_free(tmp_path):
    model_file = tmp_path / "panda.xml"
    model_file.write_text(
        """<mujoco><compiler angle="radian"/>
        <worldbody><body name="attachment"/></worldbody>
        </mujoco>""",
        encoding="utf-8",
    )
    model = panda_model(model_file, generate(1))
    tool = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")
    attachment = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "attachment")
    disk_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "disk_free")
    assert model.body_parentid[tool] == attachment
    assert model.jnt_type[disk_joint] == mujoco.mjtJoint.mjJNT_FREE


def test_missing_attachment_is_rejected(tmp_path):
    model_file = tmp_path / "missing.xml"
    model_file.write_text("<mujoco><compiler/><worldbody/></mujoco>", encoding="utf-8")
    with pytest.raises(ValueError, match="attachment"):
        panda_model(model_file, generate(1))


def test_mjlab_entities_keep_tool_and_separate_disk(tmp_path):
    model_file = tmp_path / "panda.xml"
    model_file.write_text(
        '<mujoco><compiler/><worldbody><body name="attachment"/></worldbody></mujoco>',
        encoding="utf-8",
    )
    robot = panda_spec(model_file, generate(15)).compile()
    disk = disk_spec().compile()
    assert mujoco.mj_name2id(robot, mujoco.mjtObj.mjOBJ_SITE, "tool_mount") >= 0
    assert mujoco.mj_name2id(robot, mujoco.mjtObj.mjOBJ_BODY, "disk") == -1
    assert mujoco.mj_name2id(robot, mujoco.mjtObj.mjOBJ_GEOM, "floor") == -1
    joint = mujoco.mj_name2id(disk, mujoco.mjtObj.mjOBJ_JOINT, "disk_free")
    geom = mujoco.mj_name2id(disk, mujoco.mjtObj.mjOBJ_GEOM, "disk_geom")
    assert disk.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
    assert disk.geom_size[geom, :2] == pytest.approx((0.03, 0.015))


def test_start_validation_rejects_tool_through_floor(tmp_path):
    model_file = tmp_path / "panda.xml"
    model_file.write_text(
        '<mujoco><compiler/><worldbody><body name="attachment" '
        'pos=".44 0 .1876" quat="0 1 0 0"><joint name="joint1" type="hinge"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    validate_start(model_file, generate(15), {})
    with pytest.raises(ValueError, match="initial pose"):
        validate_start(model_file, generate(1), {})


def test_start_validation_rejects_disk_reset_region(tmp_path):
    model_file = tmp_path / "panda.xml"
    model_file.write_text(
        '<mujoco><compiler/><worldbody><body name="attachment" '
        'pos=".52 0 .14" quat="0 1 0 0"><joint name="joint1" type="hinge"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disk_reset_region"):
        validate_start(model_file, generate(15), {})
