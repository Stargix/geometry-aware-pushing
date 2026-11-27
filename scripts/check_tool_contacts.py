"""Compare tool-disk pushes in native MuJoCo and MuJoCo Warp, one generated tool at a time.

MuJoCo Warp generates at most one contact for some collision pairs (for example
cylinder-mesh), where native MuJoCo generates several, so a push can play out
differently on the GPU. ``check_contacts.py`` showed this for three hand-made
pushers; this script checks the generated tools a training run would use.

Each tool is a kinematic (mocap) body held in the orientation the mount has at
the pushing task's start posture, lowered so its lowest sampled surface point is
at the task's 2 cm floor margin, and placed with its forward-most low point 1 cm
behind the disk. It then moves 12 cm at 5 cm/s along each push direction and
holds. Push directions cover the start angles of the evaluation paths (curves
start 30-50 degrees off +x). Both simulators use the task's simulation options.

Reported per tool and direction: disk displacement in each simulator, the final
disk-position difference, the most simultaneous tool-disk contacts and the steps
with contact. A difference above ``--tolerance`` (default 1 cm, 40 % of the
2.5 cm path rule) is flagged; flagged tools need a closer look before their
results are interpreted. This is a contact check, not a policy evaluation, and
the rigid mocap body ignores the arm's compliance.
"""

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch

from effector_geometry import generate
from effector_geometry.contact_starts import front_point, rim_clearance
from effector_geometry.geometry import sample_surface
from effector_geometry.mjcf import add_tool, as_xml
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.model import Tool
from effector_geometry.panda import PUSHING_START_JOINTS, panda_model
from effector_geometry.protocol import protocol_tool

DISK_RADIUS, DISK_HEIGHT = 0.03, 0.03
FLOOR_MARGIN = 0.02
TIMESTEP, IMPRATIO = 0.005, 10
SPEED, DISTANCE, HOLD = 0.05, 0.12, 0.5
DIRECTIONS = (0.0, 40.0, -40.0)


def mount_pose(panda_xml):
    """World orientation (WXYZ) of the tool mount at the pushing start posture."""
    model = panda_model(panda_xml, generate(15))
    data = mujoco.MjData(model)
    for name, value in PUSHING_START_JOINTS.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_mount")
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    return quat


def placements(tool, quat):
    """Mocap start position per push direction, or None where the tool cannot push."""
    local, _, _ = sample_surface(tool, count=2048, seed=tool.seed)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    points = torch.tensor(local @ rotation.reshape(3, 3).T, dtype=torch.float64)
    height = FLOOR_MARGIN - points[:, 2].min()
    heights = (points[:, 2] + height)[None]
    result = []
    for angle in DIRECTIONS:
        direction = torch.tensor([[math.cos(math.radians(angle)), math.sin(math.radians(angle))]])
        planar = points[None, :, :2]
        # With the mount at the origin, where is the forward-most low point?
        _, along, lateral, any_low = front_point(
            planar, heights, torch.zeros(1, 2, dtype=torch.float64), direction, DISK_HEIGHT
        )
        if not any_low.item():
            result.append(None)
            continue
        # Shift the mount so that point sits 1 cm behind the rim, on the line.
        normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1)
        offset = -(DISK_RADIUS + 0.01 + along) * direction - lateral * normal
        clearance = rim_clearance(
            planar + offset[:, None], heights, torch.zeros(1, 2), DISK_HEIGHT, DISK_RADIUS
        )
        if clearance.item() <= 0.0:
            result.append(None)
            continue
        result.append((offset[0].numpy(), float(height), direction[0].numpy()))
    return result


def scene(tool, quat):
    root = ET.Element("mujoco", model="tool_contact_check")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=str(TIMESTEP), impratio=str(IMPRATIO))
    ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="2 2 .1", friction="0.8 0.005 0.0001"
    )
    disk = ET.SubElement(world, "body", name="disk", pos=f"0 0 {DISK_HEIGHT / 2 + 1e-4}")
    ET.SubElement(disk, "freejoint", name="disk_free")
    ET.SubElement(
        disk,
        "geom",
        name="disk_geom",
        type="cylinder",
        size=f"{DISK_RADIUS} {DISK_HEIGHT / 2}",
        mass="0.1",
        friction="0.6 0.005 0.0001",
    )
    body = add_tool(root, tool, pos=(0.0, 0.0, 0.5), quat=quat)
    body.set("mocap", "true")
    return mujoco.MjModel.from_xml_string(as_xml(root))


def contact_count(pairs, tool_geoms, disk_geom):
    return sum(
        (int(a) == disk_geom and int(b) in tool_geoms)
        or (int(b) == disk_geom and int(a) in tool_geoms)
        for a, b in pairs
    )


def trajectory(start, direction, height, steps):
    """Mocap positions (steps, 3) for one push."""
    travel = np.minimum(np.arange(1, steps + 1) * TIMESTEP * SPEED, DISTANCE)
    planar = start[None] + travel[:, None] * direction[None]
    return np.column_stack((planar, np.full(steps, height)))


def run_native(model, paths, tool_geoms, disk_geom):
    results = []
    for path in paths:
        data = mujoco.MjData(model)
        data.mocap_pos[0] = path[0]
        mujoco.mj_forward(model, data)
        most, active = 0, 0
        for position in path:
            data.mocap_pos[0] = position
            mujoco.mj_step(model, data)
            pairs = [(data.contact[i].geom1, data.contact[i].geom2) for i in range(data.ncon)]
            count = contact_count(pairs, tool_geoms, disk_geom)
            most, active = max(most, count), active + (count > 0)
        results.append({"xy": data.qpos[:2].copy(), "contacts": most, "active_steps": active})
    return results


def host_array(value):
    """Copy a MuJoCo Warp array to CPU NumPy."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def run_warp(model, paths, tool_geoms, disk_geom, device):
    from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

    sim = Simulation(
        num_envs=len(paths),
        cfg=SimulationCfg(mujoco=MujocoCfg(timestep=TIMESTEP, impratio=IMPRATIO)),
        model=model,
        device=device,
    )
    stacked = torch.as_tensor(np.stack(paths), dtype=torch.float32, device=device)
    sim.data.mocap_pos[:, 0] = stacked[:, 0]
    sim.forward()
    most = np.zeros(len(paths), dtype=int)
    active = np.zeros(len(paths), dtype=int)
    for step in range(stacked.shape[1]):
        sim.data.mocap_pos[:, 0] = stacked[:, step]
        sim.step()
        count = int(host_array(sim.data.nacon).reshape(-1)[0])
        geoms = host_array(sim.data.contact.geom)[:count]
        worlds = host_array(sim.data.contact.worldid)[:count]
        for world in range(len(paths)):
            contacts = contact_count(geoms[worlds == world], tool_geoms, disk_geom)
            most[world] = max(most[world], contacts)
            active[world] += contacts > 0
    xy = host_array(sim.data.qpos)[:, :2].astype(np.float64)
    return [
        {"xy": xy[w], "contacts": int(most[w]), "active_steps": int(active[w])}
        for w in range(len(paths))
    ]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--tool-seeds", type=int, nargs="*", default=[15])
    parser.add_argument("--designs", type=Path, nargs="*", default=[])
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--native-only", action="store_true", help="Skip Warp (local tests)")
    parser.add_argument(
        "--mesh-parts",
        action="store_true",
        help="Check the tools as multi-tool training simulates them (non-mesh parts as meshes)",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to overwrite results: {args.out}")
    tools = [protocol_tool(seed) for seed in args.tool_seeds] + [Tool.load(p) for p in args.designs]
    if args.mesh_parts:
        tools = [mesh_parts(tool) for tool in tools]
    if not tools:
        parser.error("Give --tool-seeds or --designs")
    quat = mount_pose(args.panda_xml)
    steps = int(round((DISTANCE / SPEED + HOLD) / TIMESTEP))
    report, flagged = [], []
    print(
        "tool         topology        direction | disk moved native/warp | difference | "
        "contacts native/warp | contact steps native/warp"
    )
    for tool in tools:
        model = scene(tool, quat)
        disk_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "disk_geom")
        tool_geoms = {
            i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("tool_")
        }
        cases = [
            (angle, p) for angle, p in zip(DIRECTIONS, placements(tool, quat)) if p is not None
        ]
        name = f"{tool.seed:<4d} {tool.digest[:7]}"
        if not cases:
            print(f"{name} {tool.topology:<15s} no point reaches below the disk's top; skipped")
            report.append({"seed": tool.seed, "digest": tool.digest, "skipped": True})
            continue
        paths = [
            trajectory(offset, direction, height, steps) for _, (offset, height, direction) in cases
        ]
        native = run_native(model, paths, tool_geoms, disk_geom)
        warp = (
            None if args.native_only else run_warp(model, paths, tool_geoms, disk_geom, args.device)
        )
        rows = []
        for i, (angle, _) in enumerate(cases):
            row = {
                "direction_deg": angle,
                "native_moved_m": float(np.linalg.norm(native[i]["xy"])),
                "native_contacts": native[i]["contacts"],
                "native_active_steps": native[i]["active_steps"],
            }
            text = f"{name} {tool.topology:<15s} {angle:+9.0f} | {row['native_moved_m'] * 100:6.2f}"
            if warp is not None:
                difference = float(np.linalg.norm(native[i]["xy"] - warp[i]["xy"]))
                row |= {
                    "warp_moved_m": float(np.linalg.norm(warp[i]["xy"])),
                    "difference_m": difference,
                    "warp_contacts": warp[i]["contacts"],
                    "warp_active_steps": warp[i]["active_steps"],
                    "flagged": difference > args.tolerance,
                }
                text += (
                    f" / {row['warp_moved_m'] * 100:6.2f} cm | {difference * 100:6.2f} cm | "
                    f"{row['native_contacts']:2d} / {row['warp_contacts']:2d} | "
                    f"{row['native_active_steps']:4d} / {row['warp_active_steps']:4d}"
                    + ("  FLAGGED" if row["flagged"] else "")
                )
            else:
                text += f" cm | native only | {row['native_contacts']:2d} | {row['native_active_steps']:4d}"
            print(text)
            rows.append(row)
        if any(r.get("flagged") for r in rows):
            flagged.append(tool.seed)
        report.append(
            {"seed": tool.seed, "digest": tool.digest, "topology": tool.topology, "cases": rows}
        )
    if not args.native_only:
        print(
            f"Flagged tools (difference above {args.tolerance * 100:.1f} cm): {flagged or 'none'}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "tolerance_m": args.tolerance,
            "flagged": flagged,
            "tools": report,
            "native_only": args.native_only,
            "mesh_parts": args.mesh_parts,
        }
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Summary written to {args.out}")


if __name__ == "__main__":
    main()
