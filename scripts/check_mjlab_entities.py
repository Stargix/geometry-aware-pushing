"""Compile and step separate Panda and disk entities in mjlab."""

import argparse
from pathlib import Path

import torch
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from effector_geometry import generate
from effector_geometry.mjlab_scene import disk_spec, panda_entity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = SceneCfg(
        num_envs=args.num_envs,
        env_spacing=2.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={
            "robot": panda_entity(args.panda_xml, generate(args.seed)),
            "disk": EntityCfg(
                spec_fn=disk_spec,
                init_state=EntityCfg.InitialStateCfg(pos=(0.55, 0.0, 0.016)),
            ),
        },
    )
    scene = Scene(cfg, device=args.device)
    model = scene.compile()
    sim = Simulation(
        num_envs=args.num_envs,
        cfg=SimulationCfg(mujoco=MujocoCfg(impratio=10)),
        model=model,
        device=args.device,
    )
    scene.initialize(sim.mj_model, sim.model, sim.data)
    scene.reset()
    robot = scene["robot"]
    robot_pose = robot.data.default_root_state[:, :7].clone()
    robot_pose[:, :3] += scene.env_origins
    robot.write_mocap_pose_to_sim(robot_pose)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    disk = scene["disk"]
    disk_pose = disk.data.default_root_state[:, :7].clone()
    disk_pose[:, :3] += scene.env_origins
    disk.write_root_link_pose_to_sim(disk_pose)
    disk.write_root_link_velocity_to_sim(disk.data.default_root_state[:, 7:13])
    scene.write_data_to_sim()
    sim.forward()
    relative_disk = disk.data.root_link_pos_w - robot.data.root_link_pos_w
    if not bool((torch.linalg.vector_norm(relative_disk, dim=-1) < 1.0).all()):
        raise RuntimeError("Panda and disk do not share the same environment origin")
    for _ in range(10):
        scene.write_data_to_sim()
        sim.step()
        scene.update(0.002)
    if not bool(torch.isfinite(sim.data.qpos).all()):
        raise RuntimeError("Non-finite simulation state")
    print(f"{args.num_envs} Panda and disk entities stepped with finite positions")


if __name__ == "__main__":
    main()
