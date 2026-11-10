"""Compare controlled tool-disk pushes in native MuJoCo and MuJoCo Warp."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from effector_geometry import generate
from effector_geometry.panda import panda_model


def model_for(shape):
    if shape not in {"sphere", "cylinder", "mesh"}:
        raise ValueError(f"Unsupported pusher shape: {shape}")
    size = {"sphere": "0.03", "cylinder": "0.03 0.03"}.get(shape)
    geom_attributes = (
        f'type="{shape}" size="{size}"' if size is not None else 'type="mesh" mesh="pusher_mesh"'
    )
    mesh_asset = (
        """<asset><mesh name="pusher_mesh" vertex="
        -.03 -.03 -.03   .03 -.03 -.03   .03 .03 -.03   -.03 .03 -.03
        -.03 -.03 .03    .03 -.03 .03    .03 .03 .03    -.03 .03 .03"/></asset>"""
        if shape == "mesh"
        else ""
    )
    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast" impratio="10"/>
      {mesh_asset}
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" friction=".8 .005 .0001"/>
        <body name="disk" pos="0 0 .0151">
          <freejoint/>
          <geom type="cylinder" size=".03 .015" mass=".1" friction=".6 .005 .0001"/>
        </body>
        <body name="pusher" mocap="true" pos="-.1 0 .032">
          <geom name="pusher_geom" {geom_attributes} friction=".7 .005 .0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def host_array(value):
    """Copy a MuJoCo Warp tensor to CPU NumPy for diagnostic summaries."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def warp_contact_pairs(data):
    count = int(host_array(data.nacon).reshape(-1)[0])
    return host_array(data.contact.geom)[:count]


def pair_contact_count(pairs, tool_geom_ids, object_geom_id):
    return sum(
        (int(first) == object_geom_id and int(second) in tool_geom_ids)
        or (int(second) == object_geom_id and int(first) in tool_geom_ids)
        for first, second in pairs
    )


def native_contact_pairs(data):
    return [(data.contact[index].geom1, data.contact[index].geom2) for index in range(data.ncon)]


def check_robot(panda_xml, device, tool_seed):
    """Compare the same open-loop joint targets on the complete Panda scene."""
    tool = generate(tool_seed)
    model = panda_model(panda_xml, tool)
    config = MujocoCfg(timestep=0.002, impratio=10)
    config.apply(model)
    native = mujoco.MjData(model)
    home = np.array([0, 0.1964, 0, -2.5944, 0, 2.7907, -0.7853])
    native.qpos[:7] = home
    native.qpos[7:14] = [0.52, 0, 0.0151, 1, 0, 0, 0]
    native.ctrl[:] = home
    mujoco.mj_forward(model, native)
    head = next(part for part in tool.parts if part.role.startswith("head:"))
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tool_{head.name}")
    disk_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "disk_geom")
    tool_geoms = {
        index for index in range(model.ngeom) if (model.geom(index).name or "").startswith("tool_")
    }
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_mount")
    if geom < 0 or disk_geom < 0 or site < 0:
        raise ValueError("The reference tool geometry or mount is missing")
    orientation = native.site_xmat[site].reshape(3, 3).copy()
    limits = model.jnt_range[:7]

    def solve(target, start):
        def error(q):
            native.qpos[:7] = q
            mujoco.mj_forward(model, native)
            rotation = Rotation.from_matrix(orientation @ native.site_xmat[site].reshape(3, 3).T)
            return np.r_[
                native.geom_xpos[geom] - target, rotation.as_rotvec() * 0.2, (q - start) * 0.001
            ]

        result = least_squares(error, start, bounds=(limits[:, 0] + 0.001, limits[:, 1] - 0.001))
        if np.linalg.norm(error(result.x)[:3]) > 0.005:
            raise RuntimeError("Reference pushing pose is not reachable")
        return result.x

    approach = solve(np.array([0.455, 0, 0.04]), home)
    end = solve(np.array([0.56, 0, 0.04]), approach)
    native.qpos[:7] = home
    native.qvel[:] = 0
    native.ctrl[:] = home
    mujoco.mj_forward(model, native)
    sim = Simulation(num_envs=1, cfg=SimulationCfg(mujoco=config), model=model, device=device)
    sim.data.qpos[0] = torch.as_tensor(native.qpos.copy(), device=device)
    sim.data.qvel[0] = torch.as_tensor(native.qvel.copy(), device=device)
    sim.data.ctrl[0] = torch.as_tensor(native.ctrl.copy(), device=device)
    sim.forward()
    initial_xy = native.qpos[7:9].copy()
    warp_initial_xy = sim.data.qpos[0, 7:9].detach().cpu().double()
    native_max_contacts = 0
    warp_max_contacts = 0
    native_contact_steps = 0
    warp_contact_steps = 0
    for start, finish, steps in ((home, approach, 500), (approach, end, 1000), (end, end, 250)):
        for step in range(steps):
            target = start + (finish - start) * ((step + 1) / steps)
            native.ctrl[:] = target
            sim.data.ctrl[0] = torch.as_tensor(target, device=device)
            mujoco.mj_step(model, native)
            sim.step()
            native_contacts = pair_contact_count(
                native_contact_pairs(native), tool_geoms, disk_geom
            )
            warp_contacts = pair_contact_count(warp_contact_pairs(sim.data), tool_geoms, disk_geom)
            native_max_contacts = max(native_max_contacts, native_contacts)
            warp_max_contacts = max(warp_max_contacts, warp_contacts)
            native_contact_steps += native_contacts > 0
            warp_contact_steps += warp_contacts > 0
    native_xy = torch.tensor(native.qpos[7:9].copy())
    warp_xy = sim.data.qpos[0, 7:9].detach().cpu().double()
    print(
        f"Panda tool{tool_seed} native={native_xy.tolist()} warp={warp_xy.tolist()} "
        f"difference={torch.linalg.vector_norm(native_xy - warp_xy).item():.4f} m; "
        f"tool-disk contacts max native/warp={native_max_contacts}/{warp_max_contacts}, "
        f"active steps={native_contact_steps}/{warp_contact_steps}"
    )
    native_displacement = np.linalg.norm(native_xy.numpy() - initial_xy)
    warp_displacement = torch.linalg.vector_norm(warp_xy - warp_initial_xy).item()
    if (
        native_max_contacts == 0
        or warp_max_contacts == 0
        or native_displacement < 0.02
        or warp_displacement < 0.02
        or min(native_xy[0].item(), warp_xy[0].item()) < 0.54
    ):
        raise RuntimeError("The reference controller did not push the disk in both simulators")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--panda-xml", type=Path, help="Also compare a full Panda push")
    parser.add_argument(
        "--panda-tool-seed", type=int, default=1, help="Generated tool seed for the Panda push"
    )
    args = parser.parse_args()
    for shape in ("sphere", "cylinder", "mesh"):
        model = model_for(shape)
        config = MujocoCfg(timestep=0.002, impratio=10)
        config.apply(model)
        native = mujoco.MjData(model)
        sim = Simulation(
            num_envs=1, cfg=SimulationCfg(mujoco=config), model=model, device=args.device
        )
        initial_xy = native.qpos[:2].copy()
        pusher_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
        disk_geom = next(
            index
            for index in range(model.ngeom)
            if model.geom(index).type == mujoco.mjtGeom.mjGEOM_CYLINDER
            and model.geom(index).name != "pusher_geom"
        )
        if pusher_geom < 0:
            raise ValueError("The pusher geometry is missing")
        native_max_contacts = 0
        warp_max_contacts = 0
        native_contact_steps = 0
        warp_contact_steps = 0
        for step in range(600):
            x = min(-0.1 + step * 0.0002, 0.02)
            native.mocap_pos[0, 0] = x
            mujoco.mj_step(model, native)
            sim.data.mocap_pos[:, 0, 0] = x
            sim.step()
            native_contacts = pair_contact_count(
                native_contact_pairs(native), {pusher_geom}, disk_geom
            )
            warp_contacts = pair_contact_count(
                warp_contact_pairs(sim.data), {pusher_geom}, disk_geom
            )
            native_max_contacts = max(native_max_contacts, native_contacts)
            warp_max_contacts = max(warp_max_contacts, warp_contacts)
            native_contact_steps += native_contacts > 0
            warp_contact_steps += warp_contacts > 0
        native_xy = torch.tensor(native.qpos[:2].copy())
        warp_xy = sim.data.qpos[0, :2].detach().cpu().double()
        print(
            f"{shape} native={native_xy.tolist()} warp={warp_xy.tolist()} "
            f"difference={torch.linalg.vector_norm(native_xy - warp_xy).item():.4f} m; "
            f"tool-disk contacts max native/warp={native_max_contacts}/{warp_max_contacts}, "
            f"active steps={native_contact_steps}/{warp_contact_steps}"
        )
        native_displacement = np.linalg.norm(native_xy.numpy() - initial_xy)
        warp_displacement = torch.linalg.vector_norm(warp_xy).item()
        if (
            native_max_contacts == 0
            or warp_max_contacts == 0
            or native_displacement < 0.04
            or warp_displacement < 0.04
        ):
            raise RuntimeError(f"{shape} did not produce a comparable disk push")
    if args.panda_xml:
        check_robot(args.panda_xml, args.device, args.panda_tool_seed)


if __name__ == "__main__":
    main()
