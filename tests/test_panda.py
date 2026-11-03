"""Checks for mounting the tool and compiling a free-object scene."""

import mujoco
import pytest

from effector_geometry import generate
from effector_geometry.panda import panda_model
from effector_geometry.reachability import find_contact_pose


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


def test_reachability_rejects_non_panda_model():
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    with pytest.raises(ValueError, match="Panda"):
        find_contact_pose(model, generate(1))
