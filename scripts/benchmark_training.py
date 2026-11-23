"""Measure simulation throughput and GPU memory of the path task, to size multi-tool runs.

Three sweeps, each configuration in its own process so memory readings are
clean and an out-of-memory failure does not stop the others:

- envs: one tool (``--tool-seed``) at each environment count in ``--envs``;
- tools: each tool in ``--tools`` alone at ``--tool-envs`` environments, to see
  how much a tool's geometry (part count, meshes) costs;
- split: ``--envs-total`` environments divided over K processes, each with a
  different tool from ``--tools``, for each K in ``--splits``. This is one way to
  train on several tools, since MuJoCo Warp compiles one model for all worlds.

Each worker steps the baseline training task (path task, limit reward) with
random actions and reports environment steps per second and the GPU memory it
added. PPO's update adds roughly the same time again (training logs show
collection and learning time). Results go to ``--out`` as JSON.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def worker(args):
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry import generate
    from effector_geometry.pushing_task import pushing_cfg

    free_before, total = torch.cuda.mem_get_info()
    began = time.time()
    tool = generate(args.tool_seed)
    try:
        cfg = pushing_cfg(
            args.panda_xml, tool.seed, args.num_envs, tool=tool, task="path", path_reward="limit"
        )
    except ValueError as error:
        return {"status": f"rejected: {error}"}
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    env.reset()
    shape = (args.num_envs, env.action_manager.total_action_dim)
    for _ in range(args.warmup):
        env.step(torch.rand(shape, device="cuda:0") * 2 - 1)
    torch.cuda.synchronize()
    built = time.time() - began
    if args.sync_dir:
        (args.sync_dir / f"ready_{args.tool_seed}").touch()
        while not (args.sync_dir / "go").exists():
            time.sleep(0.05)
    start = time.time()
    for _ in range(args.steps):
        env.step(torch.rand(shape, device="cuda:0") * 2 - 1)
    torch.cuda.synchronize()
    end = time.time()
    free_after, _ = torch.cuda.mem_get_info()
    model = env.sim.mj_model
    return {
        "status": "ok",
        "tool_seed": tool.seed,
        "topology": tool.topology,
        "geoms": int(model.ngeom),
        "meshes": int(model.nmesh),
        "num_envs": args.num_envs,
        "steps": args.steps,
        "start": start,
        "end": end,
        "steps_per_second": args.num_envs * args.steps / (end - start),
        "build_seconds": built,
        "gpu_memory_added_gb": (free_before - free_after) / 1e9,
        "gpu_memory_total_gb": total / 1e9,
    }


def launch(args, tool_seed, num_envs, sync_dir=None):
    """Start one worker; its output goes to a log file (pipes could fill and block it)."""
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.launched += 1
    log = args.log_dir / f"worker{args.launched:03d}_tool{tool_seed}_envs{num_envs}.log"
    command = [
        sys.executable,
        __file__,
        "--worker",
        "--panda-xml",
        str(args.panda_xml),
        "--tool-seed",
        str(tool_seed),
        "--num-envs",
        str(num_envs),
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
    ]
    if sync_dir is not None:
        command += ["--sync-dir", str(sync_dir)]
    with open(log, "w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, text=True)
    process.log = log
    return process


def collect(process):
    process.wait()
    lines = process.log.read_text(errors="replace").splitlines()
    for line in reversed(lines):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    tail = (lines or ["no output"])[-1]
    return {"status": f"failed (exit {process.returncode}, see {process.log}): {tail[:200]}"}


def run_one(args, tool_seed, num_envs):
    return collect(launch(args, tool_seed, num_envs))


def run_split(args, tools, total, sync_dir):
    sync_dir.mkdir(parents=True)
    each = total // len(tools)
    processes = [launch(args, seed, each, sync_dir) for seed in tools]
    deadline = time.time() + args.ready_timeout
    while time.time() < deadline:
        ready = len(list(sync_dir.glob("ready_*")))
        if ready == len(tools) or any(p.poll() is not None for p in processes):
            break
        time.sleep(0.5)
    (sync_dir / "go").touch()
    results = [collect(p) for p in processes]
    good = [r for r in results if r["status"] == "ok"]
    entry = {"processes": len(tools), "envs_per_process": each, "workers": results}
    if len(good) == len(tools):
        window = max(r["end"] for r in good) - min(r["start"] for r in good)
        entry["steps_per_second"] = sum(r["num_envs"] * r["steps"] for r in good) / window
        entry["gpu_memory_added_gb"] = sum(r["gpu_memory_added_gb"] for r in good)
    return entry


def show(label, result):
    if result.get("status", "ok") != "ok" or "steps_per_second" not in result:
        print(f"{label}: {result.get('status', 'incomplete')}")
        return
    print(
        f"{label}: {result['steps_per_second'] / 1e3:8.1f} k steps/s, "
        f"{result['gpu_memory_added_gb']:5.1f} GB"
        + (f", {result['topology']}, {result['geoms']} geoms" if "topology" in result else "")
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--envs", type=int, nargs="*", default=[1024, 4096, 8192, 16384])
    parser.add_argument("--tools", type=int, nargs="*", default=[15, 3, 5, 8, 9, 12, 13, 14])
    parser.add_argument("--tool-envs", type=int, default=4096)
    parser.add_argument("--splits", type=int, nargs="*", default=[1, 2, 4, 8])
    parser.add_argument("--envs-total", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--ready-timeout", type=float, default=900.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--num-envs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sync-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print("RESULT " + json.dumps(worker(args)), flush=True)
        return
    if args.out is None or args.out.exists():
        parser.error("--out must name a new file")
    args.log_dir = args.out.parent / f"{args.out.stem}_logs"
    args.launched = 0

    report = {"steps": args.steps, "envs": [], "tools": [], "splits": []}
    # The first worker compiles the Warp kernels; later ones reuse the cache.
    print("Warming the kernel cache...")
    run_one(args, args.tool_seed, 256)
    for num_envs in args.envs:
        result = run_one(args, args.tool_seed, num_envs)
        report["envs"].append(result)
        show(f"envs {num_envs:6d} (tool {args.tool_seed})", result)
    for seed in args.tools:
        result = run_one(args, seed, args.tool_envs)
        report["tools"].append(result)
        show(f"tool {seed:4d} ({args.tool_envs} envs)", result)
    # Splits use only tools the start posture accepts and that ran on their own.
    usable = [r["tool_seed"] for r in report["tools"] if r["status"] == "ok"]
    for k in args.splits:
        if k > len(usable):
            print(f"split {k}: only {len(usable)} usable tools; skipped")
            continue
        tools = usable[:k]
        sync_dir = args.out.parent / f"{args.out.stem}_sync_{k}"
        entry = run_split(args, tools, args.envs_total, sync_dir)
        report["splits"].append(entry)
        show(f"split {k} processes x {entry['envs_per_process']} envs", entry)
        for result in entry["workers"]:
            if result["status"] != "ok":
                print(f"  worker: {result['status']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Benchmark written to {args.out}")


if __name__ == "__main__":
    main()
