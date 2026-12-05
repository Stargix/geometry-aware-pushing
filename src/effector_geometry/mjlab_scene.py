"""Panda and disk entities for mjlab, using the existing generated tool."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .geometry import local_mesh, world_mesh
from .model import Tool
from .panda import PUSHING_START_JOINTS, panda_model, panda_scene_xml

# The disk reset region ends at 3.04 cm; a raised start keeps the tool 5 mm above it.
START_CLEARANCE = 0.0354


def mesh_parts(tool: Tool) -> Tool:
    """The tool with every part except the mount as a convex mesh.

    mjlab's per-world variants may differ only in mesh geoms, so tools trained
    together in one model are converted. Boxes convert exactly; spheres and
    ellipsoids become 642-vertex icospheres (inside the true surface by about
    0.1 % of the radius). The mount cylinder is the same on every tool and stays.
    """
    parts = []
    for part in tool.parts:
        if part.role == "mount" or part.kind == "mesh":
            parts.append(part)
            continue
        vertices = tuple(tuple(float(x) for x in v) for v in local_mesh(part).vertices)
        parts.append(replace(part, kind="mesh", size=(), vertices=vertices))
    return replace(tool, parts=tuple(parts))


def start_posture(panda_xml: Path, tool: Tool) -> dict[str, float]:
    """Arm posture for the start of an episode with this tool.

    The standard posture is kept when the tool fits it (``validate_start``).
    Otherwise the mount is raised, with its orientation unchanged, until the
    tool's lowest point is 5 mm above the disk reset region, and the posture is
    found by inverse kinematics. 35 of the first 100 generated tools need this.
    """
    try:
        validate_start(panda_xml, tool, PUSHING_START_JOINTS)
        return dict(PUSHING_START_JOINTS)
    except ValueError:
        pass
    lift = required_lift(panda_xml, tool)
    if lift <= 0.0:  # raising would not help: report why the standard posture fails
        validate_start(panda_xml, tool, PUSHING_START_JOINTS)
    return raised_posture(panda_xml, tool, lift)  # validated there


def shared_start_posture(panda_xml: Path, tools: list[Tool]) -> tuple[dict[str, float], float]:
    """One start posture for every tool in ``tools`` (the ``start_shared`` probe).

    The mount rises from the standard posture by the largest lift any of the
    tools needs (``required_lift``), so each clears the floor and the disk reset
    region with at least ``START_CLEARANCE``; every tool then starts the same way.
    Returns the posture and the lift in metres.
    """
    mount = _standard_mount(panda_xml, tools[0])[4:]
    lift = max(required_lift(panda_xml, t, mount) for t in tools)
    return raised_posture(panda_xml, tools[0], lift), lift


def _standard_mount(panda_xml: Path, tool: Tool):
    """Model, data, joint addresses and the mount's pose in the standard posture."""
    model = panda_model(panda_xml, tool)
    data = mujoco.MjData(model)
    names = list(PUSHING_START_JOINTS)
    addresses = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in names
    ]
    data.qpos[addresses] = [PUSHING_START_JOINTS[name] for name in names]
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_mount")
    position = data.site_xpos[site].copy()
    orientation = data.site_xmat[site].reshape(3, 3).copy()
    return model, data, addresses, site, position, orientation


def lowest_point(tool: Tool, position: np.ndarray, orientation: np.ndarray) -> float:
    """Height of the tool's lowest point with the mount at ``position``, ``orientation``."""
    vertices = np.concatenate([world_mesh(p).vertices for p in tool.parts if p.role != "mount"])
    return float((vertices @ orientation.T + position)[:, 2].min())


def required_lift(panda_xml: Path, tool: Tool, mount=None) -> float:
    """How far the mount must rise from the standard posture for the tool's lowest
    point to sit ``START_CLEARANCE`` above the floor (0 if it already does).

    ``mount`` = (position, orientation) of the mount in the standard posture, to
    reuse across many tools (the arm's kinematics do not depend on the tool).
    """
    if mount is None:
        mount = _standard_mount(panda_xml, tool)[4:]
    return max(0.0, START_CLEARANCE - lowest_point(tool, *mount))


def raised_posture(panda_xml: Path, tool: Tool, lift: float) -> dict[str, float]:
    """The standard posture with the mount raised by ``lift`` metres, orientation kept
    (inverse kinematics); the standard posture itself for ``lift`` = 0."""
    if lift <= 0.0:
        return dict(PUSHING_START_JOINTS)
    return offset_posture(panda_xml, tool, (0.0, 0.0, lift))


def offset_posture(panda_xml: Path, tool: Tool, offset) -> dict[str, float]:
    """The standard posture with the mount moved by ``offset`` (x, y, z metres, world
    frame), orientation kept (inverse kinematics); checked with ``validate_start``.

    Protocol v9's start-offset probes: raised (+z) or moved back towards the robot
    base (-x; the disk lies ahead, at larger x).
    """
    offset = np.asarray(offset, dtype=float)
    if not offset.any():
        return dict(PUSHING_START_JOINTS)
    from scipy.optimize import least_squares

    model, data, addresses, site, position, orientation = _standard_mount(panda_xml, tool)
    names = list(PUSHING_START_JOINTS)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]
    start = np.array([PUSHING_START_JOINTS[name] for name in names])
    target = position + offset

    def error(q):
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        rotation = data.site_xmat[site].reshape(3, 3) @ orientation.T
        twist = (
            np.array(
                [
                    rotation[2, 1] - rotation[1, 2],
                    rotation[0, 2] - rotation[2, 0],
                    rotation[1, 0] - rotation[0, 1],
                ]
            )
            * 0.5
        )
        return np.concatenate((data.site_xpos[site] - target, twist * 0.2, (q - start) * 1e-3))

    limits = model.jnt_range[joint_ids]
    result = least_squares(error, start, bounds=(limits[:, 0] + 1e-3, limits[:, 1] - 1e-3))
    if np.linalg.norm(error(result.x)[:3]) > 1e-3:
        raise ValueError(f"No raised start posture reaches the target for tool {tool.seed}")
    posture = dict(zip(names, (float(q) for q in result.x)))
    validate_start(panda_xml, tool, posture)
    return posture


def panda_variant_entity(panda_xml: Path, tools: list[Tool], joint_positions: dict[str, float]):
    """One Panda entity whose tool differs per simulated world (mjlab mesh variants).

    Worlds are assigned to tools in equal contiguous blocks; ``env.sim.world_to_variant
    ["robot"]`` gives each world's tool index. Tools must be converted with
    ``mesh_parts`` first. ``joint_positions`` is the shared default; per-tool start
    postures are set at startup.
    """
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    from .fixed_variants import FixedBaseVariantEntityCfg

    return FixedBaseVariantEntityCfg(
        variants={
            f"tool{i:02d}_{tool.digest[:8]}": partial(_variant_spec, panda_xml, tool)
            for i, tool in enumerate(tools)
        },
        init_state=EntityCfg.InitialStateCfg(joint_pos=dict(joint_positions)),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=("joint.*",)),),
        ),
    )


def _variant_spec(panda_xml: Path, tool: Tool) -> mujoco.MjSpec:
    """``panda_spec`` with absolute mesh file paths.

    The variant merge copies meshes into the scene, which does not carry the
    Panda's mesh directory, so file names must not depend on it.
    """
    spec = panda_spec(panda_xml, tool)
    meshdir = Path(spec.meshdir)
    for mesh in spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():
            mesh.file = str(meshdir / mesh.file)
    spec.meshdir = ""
    return spec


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


@dataclass(frozen=True)
class PushedObject:
    """The pushed object: the training disk, or another object for the object probes.

    Every object is 3 cm tall and rests on a flat face, so the success rule's height
    and upright checks mean the same for all. ``shape``: "cylinder" (``size`` =
    radius), "box" (half-lengths along x and y) or "hexagon" (a hexagonal prism,
    circumradius, a vertex on the x axis). The object starts unrotated.

    ``friction`` None keeps the disk's 0.6, which MuJoCo combines with the other
    surface by taking the larger value (floor 1.0, tool 0.7): the floor and the tool
    decide. A value gives the object contact priority, so that friction applies to
    every contact of the object, with the floor and with the tool.
    """

    shape: str = "cylinder"
    size: tuple[float, ...] = (0.03,)
    mass: float = 0.1
    friction: float | None = None

    def extent(self) -> tuple[float, float]:
        """Half-extents of the unrotated footprint along x and y (metres)."""
        if self.shape == "cylinder":
            return self.size[0], self.size[0]
        if self.shape == "box":
            return self.size[0], self.size[1]
        if self.shape == "hexagon":
            return self.size[0], self.size[0] * np.sqrt(3) / 2
        raise ValueError(f"Unknown object shape: {self.shape!r}")


DISK = PushedObject()
OBJECT_HALF_HEIGHT = 0.015  # every object; pushing_task.DISK_HEIGHT


def disk_spec(obj: PushedObject | None = None) -> mujoco.MjSpec:
    """Build the free pushed object (by default the disk of the Panda scene).

    The entity keeps the name "disk" whatever the object, so every task term applies.
    """
    obj = obj or DISK
    spec = mujoco.MjSpec()
    disk = spec.worldbody.add_body(name="disk")
    disk.add_freejoint(name="disk_free")
    h = OBJECT_HALF_HEIGHT
    common = dict(name="disk_geom", mass=obj.mass, rgba=(0.95, 0.38, 0.08, 1))
    if obj.shape == "cylinder":
        geom = disk.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(obj.size[0], h, 0), **common
        )
    elif obj.shape == "box":
        geom = disk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(*obj.size[:2], h), **common)
    elif obj.shape == "hexagon":
        angles = np.arange(6) * np.pi / 3
        ring = np.stack([obj.size[0] * np.cos(angles), obj.size[0] * np.sin(angles)], axis=1)
        vertices = [(x, y, z) for z in (-h, h) for x, y in ring]
        spec.add_mesh(name="disk_mesh", uservert=np.ravel(vertices).tolist())
        geom = disk.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="disk_mesh", **common)
    else:
        raise ValueError(f"Unknown object shape: {obj.shape!r}")
    geom.friction = (0.6 if obj.friction is None else obj.friction, 0.005, 0.0001)
    if obj.friction is not None:
        geom.priority = 1
    return spec


def validate_start(
    panda_xml: Path,
    tool: Tool,
    joint_positions: dict[str, float],
    obj: PushedObject | None = None,
) -> None:
    """Reject tools intersecting the floor or the disk's entire reset region.

    The box encloses every possible disk position, so the test can conservatively
    reject some feasible tools. It does not check reachability during an episode.
    With ``obj`` (the object probes), the region grows by however far the object's
    footprint reaches beyond the disk's along x and y.
    """
    grow_x, grow_y = (max(0.0, e - DISK.size[0]) for e in (obj or DISK).extent())
    root = ET.fromstring(panda_scene_xml(panda_xml, tool))
    world = root.find("worldbody")
    assert world is not None
    disk = world.find("body[@name='disk']")
    assert disk is not None
    world.remove(disk)
    ET.SubElement(
        world,
        "geom",
        name="disk_reset_region",
        type="box",
        pos=".52 0 .0152",
        size=f"{0.05 + grow_x:g} {0.07 + grow_y:g} .0152",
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
