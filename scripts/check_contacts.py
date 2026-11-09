"""Compare a controlled primitive-disk push in native MuJoCo and MuJoCo Warp."""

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
    size = {"sphere": "0.03", "cylinder": "0.03 0.03"}[shape]
    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast" impratio="10"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" friction=".8 .005 .0001"/>
        <body name="disk" pos="0 0 .0151">
          <freejoint/>
          <geom type="cylinder" size=".03 .015" mass=".1" friction=".6 .005 .0001"/>
        </body>
        <body name="pusher" mocap="true" pos="-.1 0 .032">
          <geom type="{shape}" size="{size}" friction=".7 .005 .0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def check_robot(panda_xml, device):
    """Compare the same open-loop joint targets on the complete Panda scene."""
    model = panda_model(panda_xml, generate(15))
    config = MujocoCfg(timestep=0.002, impratio=10)
    config.apply(model)
    native = mujoco.MjData(model)
    home = np.array([0, 0.1964, 0, -2.5944, 0, 2.7907, -0.7853])
    native.qpos[:7] = home
    native.qpos[7:14] = [0.52, 0, 0.0151, 1, 0, 0, 0]
    native.ctrl[:] = home
    mujoco.mj_forward(model, native)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tool_part_02")
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_mount")
    if geom < 0 or site < 0:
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
    for start, finish, steps in ((home, approach, 500), (approach, end, 1000), (end, end, 250)):
        for step in range(steps):
            target = start + (finish - start) * ((step + 1) / steps)
            native.ctrl[:] = target
            sim.data.ctrl[0] = torch.as_tensor(target, device=device)
            mujoco.mj_step(model, native)
            sim.step()
    native_xy = torch.tensor(native.qpos[7:9].copy())
    warp_xy = sim.data.qpos[0, 7:9].detach().cpu().double()
    print(
        f"Panda tool15 native={native_xy.tolist()} warp={warp_xy.tolist()} "
        f"difference={torch.linalg.vector_norm(native_xy - warp_xy).item():.4f} m"
    )
    if min(native_xy[0].item(), warp_xy[0].item()) < 0.54:
        raise RuntimeError("The reference controller did not push the disk in both simulators")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--panda-xml", type=Path, help="Also compare a full Panda push")
    args = parser.parse_args()
    for shape in ("sphere", "cylinder"):
        model = model_for(shape)
        config = MujocoCfg(timestep=0.002, impratio=10)
        config.apply(model)
        native = mujoco.MjData(model)
        sim = Simulation(
            num_envs=1, cfg=SimulationCfg(mujoco=config), model=model, device=args.device
        )
        for step in range(600):
            x = min(-0.1 + step * 0.0002, 0.02)
            native.mocap_pos[0, 0] = x
            mujoco.mj_step(model, native)
            sim.data.mocap_pos[:, 0, 0] = x
            sim.step()
        native_xy = torch.tensor(native.qpos[:2].copy())
        warp_xy = sim.data.qpos[0, :2].detach().cpu().double()
        print(
            f"{shape} native={native_xy.tolist()} warp={warp_xy.tolist()} "
            f"difference={torch.linalg.vector_norm(native_xy - warp_xy).item():.4f} m"
        )
    if args.panda_xml:
        check_robot(args.panda_xml, args.device)


if __name__ == "__main__":
    main()
