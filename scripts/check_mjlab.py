"""Smoke test one Panda/tool scene across parallel mjlab environments."""

import argparse
from pathlib import Path

import torch
from mjlab.sim.sim import Simulation, SimulationCfg

from effector_geometry import generate
from effector_geometry.panda import panda_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.num_envs <= 0 or args.steps <= 0:
        parser.error("num-envs and steps must be positive")
    model = panda_model(args.panda_xml, generate(args.seed))
    sim = Simulation(num_envs=args.num_envs, cfg=SimulationCfg(), model=model, device=args.device)
    for _ in range(args.steps):
        sim.step()
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    if not bool(torch.isfinite(sim.data.qpos).all()):
        raise RuntimeError("mjlab produced non-finite positions")
    print(f"{args.num_envs} environments, {args.steps} steps, finite qpos")
    print("All environments use the same tool. This is not a pushing or training test.")


if __name__ == "__main__":
    main()
