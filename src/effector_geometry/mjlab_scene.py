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
