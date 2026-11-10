"""Panda and disk entities for mjlab, using the existing generated tool."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from .model import Tool
from .panda import panda_scene_xml


def panda_entity(panda_xml: Path, tool: Tool, joint_positions=None):
    """Create an mjlab Panda entity using its original joint actuators."""
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        spec_fn=lambda: panda_spec(panda_xml, tool),
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=joint_positions
            or {
                "joint1": 0.0,
                "joint2": 0.0,
                "joint3": 0.0,
                "joint4": -1.57079,
                "joint5": 0.0,
                "joint6": 1.57079,
                "joint7": -0.7853,
            },
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=("joint.*",)),),
        ),
    )


def panda_spec(panda_xml: Path, tool: Tool) -> mujoco.MjSpec:
    """Build the fixed-base Panda as a separate mjlab entity.

    The scene builder also adds a floor and free disk for standalone MuJoCo.
    mjlab owns the floor and disk separately so each can be reset independently.
    """
    root = ET.fromstring(panda_scene_xml(panda_xml, tool))
    world = root.find("worldbody")
    assert world is not None
    for element in list(world):
        if element.get("name") in {"floor", "disk"}:
            world.remove(element)
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def disk_spec() -> mujoco.MjSpec:
    """Build a free disk with the dimensions and physics of the Panda scene."""
    spec = mujoco.MjSpec()
    disk = spec.worldbody.add_body(name="disk")
    disk.add_freejoint(name="disk_free")
    disk.add_geom(
        name="disk_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.03, 0.015, 0),
        mass=0.1,
        friction=(0.6, 0.005, 0.0001),
        rgba=(0.95, 0.38, 0.08, 1),
    )
    return spec


def validate_start(panda_xml: Path, tool: Tool, joint_positions: dict[str, float]) -> None:
    """Reject tools intersecting the floor or the disk's entire reset region.

    The box encloses every possible disk position, so the test can conservatively
    reject some feasible tools. It does not check reachability during an episode.
    """
    root = ET.fromstring(panda_scene_xml(panda_xml, tool))
    world = root.find("worldbody")
    assert world is not None
    disk = world.find("body[@name='disk']")
    assert disk is not None
    world.remove(disk)
    ET.SubElement(
        world, "geom", name="disk_reset_region", type="box", pos=".52 0 .0152", size=".05 .07 .0152"
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    for name, value in joint_positions.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"Panda joint missing: {name}")
        data.qpos[model.jnt_qposadr[joint_id]] = value
    mujoco.mj_forward(model, data)
    for contact in data.contact:
        names = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
        if contact.dist < -1e-4 and any(name and name.startswith("tool_") for name in names):
            if names & {"floor", "disk_reset_region"}:
                raise ValueError(f"Tool {tool.seed} intersects {names} at the initial pose")
