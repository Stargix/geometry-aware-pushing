"""Native MJCF export: the same convex parts drive visual AND collision geometry."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .geometry import bounds, local_mesh
from .model import Tool


def numbers(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in np.asarray(values).ravel())


def add_tool(
    root: ET.Element,
    tool: Tool,
    *,
    name: str = "tool",
    pos=(0, 0, 0),
    quat=(1, 0, 0, 0),
    free: bool = False,
) -> ET.Element:
    """Attach one rigid body to an MJCF model. Prefixes permit multiple tools.

    If embedding in another robot, move the returned body under the flange body.
    Coordinates and surface points remain in the mount frame, in metres.
    """
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "material", name=f"{name}_blue", rgba="0.10 0.40 0.83 1", specular="0", shininess="0"
    )
    ET.SubElement(
        asset, "material", name=f"{name}_grey", rgba="0.20 0.24 0.30 1", specular="0", shininess="0"
    )
    world = root.find("worldbody")
    if world is None:
        world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name=name, pos=numbers(pos), quat=numbers(quat))
    if free:
        ET.SubElement(body, "freejoint", name=f"{name}_free")
    for part in tool.parts:
        attributes = {
            "name": f"{name}_{part.name}",
            "type": part.kind,
            "pos": numbers(part.pos),
            "quat": numbers(part.quat),
            "density": str(part.density),
            "friction": "0.7 0.005 0.0001",
            "material": f"{name}_grey" if part.role == "mount" else f"{name}_blue",
            "rgba": "0.20 0.24 0.30 1" if part.role == "mount" else "0.10 0.40 0.83 1",
        }
        if part.kind == "mesh":
            mesh = local_mesh(part)
            mesh_name = f"{name}_{part.name}_mesh"
            ET.SubElement(
                asset,
                "mesh",
                name=mesh_name,
                vertex=numbers(mesh.vertices),
                face=" ".join(str(int(x)) for x in mesh.faces.ravel()),
                inertia="convex",
            )
            attributes["mesh"] = mesh_name
        else:
            attributes["size"] = numbers(part.size)
        ET.SubElement(body, "geom", **attributes)
    ET.SubElement(
        body, "site", name=f"{name}_mount", pos="0 0 0", size="0.004", rgba="0.1 0.8 0.7 1"
    )
    return body


def model_root() -> ET.Element:
    root = ET.Element("mujoco", model="procedural_rigid_effector")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 0")
    ET.SubElement(root, "asset")
    ET.SubElement(root, "worldbody")
    return root


def as_xml(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def tool_xml(tool: Tool, *, free: bool = False) -> str:
    root = model_root()
    add_tool(root, tool, free=free)
    return as_xml(root)


def inspection_xml(tool: Tool) -> str:
    """A mounted tool hanging down from its flange, not a learned robot rollout."""
    root = model_root()
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1200", offheight="1000")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(
        visual, "headlight", ambient="0.45 0.45 0.45", diffuse="0.55 0.55 0.55", specular="0 0 0"
    )
    ET.SubElement(visual, "rgba", haze="0.96 0.97 0.98 1")
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        width="512",
        height="3072",
        rgb1="0.91 0.94 0.97",
        rgb2="0.98 0.98 0.98",
    )
    ET.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        width="512",
        height="512",
        rgb1="0.90 0.91 0.92",
        rgb2="0.95 0.96 0.97",
    )
    ET.SubElement(
        asset,
        "material",
        name="ground",
        texture="grid",
        texrepeat="12 12",
        reflectance="0",
        specular="0",
        shininess="0",
    )
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 .01", material="ground")
    ET.SubElement(
        world, "light", pos="-.4 -.5 1.5", dir=".2 .2 -1", diffuse=".6 .6 .6", specular="0 0 0"
    )
    bb = bounds(tool)
    z = float(bb[1, 2] + 0.025)
    add_tool(root, tool, pos=(0, 0, z), quat=(0, 1, 0, 0))
    return as_xml(root)
