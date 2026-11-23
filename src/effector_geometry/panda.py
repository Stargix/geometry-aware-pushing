"""Build a Panda scene with one generated rigid tool and a free disk.

The Panda model must be supplied from MuJoCo Menagerie. This module builds a
scene, not a controller or a learned policy.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from .mjcf import add_tool, as_xml
from .model import Tool

# Arm posture at the start of every pushing episode, chosen for the default tool.
PUSHING_START_JOINTS = {
    "joint1": 0.0,
    "joint2": 0.1964,
    "joint3": 0.0,
    "joint4": -2.5944,
    "joint5": 0.0,
    "joint6": 2.7907,
    "joint7": -0.7853,
}


def panda_scene_xml(panda_xml: Path, tool: Tool) -> str:
    """Attach a tool to the Menagerie no-hand Panda's attachment body."""
    panda_xml = Path(panda_xml).resolve()
    root = ET.parse(panda_xml).getroot()
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError("Panda XML must have a compiler element")
    meshdir = Path(compiler.get("meshdir", ""))
    compiler.set("meshdir", str((panda_xml.parent / meshdir).resolve()))
    attachment = root.find(".//body[@name='attachment']")
    if attachment is None:
        raise ValueError("Expected the Menagerie Panda no-hand attachment body")
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Panda model has no worldbody")
    # The original home keyframe has seven qpos values. Adding the disk's free
    # joint changes nq, so callers set their desired initial state explicitly.
    keyframes = root.find("keyframe")
    if keyframes is not None:
        root.remove(keyframes)
    body = add_tool(root, tool)
    world.remove(body)
    attachment.append(body)
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="2 2 .1",
        friction="0.8 0.005 0.0001",
        rgba=".85 .86 .88 1",
    )
    disk = ET.SubElement(world, "body", name="disk", pos=".55 0 .016")
    ET.SubElement(disk, "freejoint", name="disk_free")
    ET.SubElement(
        disk,
        "geom",
        name="disk_geom",
        type="cylinder",
        size=".03 .015",
        mass=".1",
        friction=".6 .005 .0001",
        rgba=".95 .38 .08 1",
    )
    return as_xml(root)


def panda_model(panda_xml: Path, tool: Tool) -> mujoco.MjModel:
    """Compile the scene using native MuJoCo."""
    return mujoco.MjModel.from_xml_string(panda_scene_xml(panda_xml, tool))
