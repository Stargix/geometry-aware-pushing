"""Compare a controlled primitive-disk push in native MuJoCo and MuJoCo Warp."""

import argparse

import mujoco
import torch
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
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


if __name__ == "__main__":
    main()
