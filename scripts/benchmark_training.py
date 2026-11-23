"""Measure simulation throughput and GPU memory of the path task, to size multi-tool runs.

Sweeps, each configuration in its own process so memory readings are clean
and an out-of-memory failure does not stop the others:

- envs: one tool (``--tool-seed``) at each environment count in ``--envs``;
- tools: each tool in ``--tools`` alone at ``--tool-envs`` environments, to see
  how much a tool's geometry (part count, meshes) costs;
- multi: the first K tools of ``--multi-tools`` in one batched model (the
  multi-tool task, with the geometry observation), for each K in
  ``--multi-counts`` and each environment count in ``--multi-envs``;
- split: ``--envs-total`` environments divided over K processes, one tool each,
  for each K in ``--splits`` (off by default: on a 1/7 B200 slice four processes
  lost half the throughput, job 17).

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

    cuda = args.device.startswith("cuda")
    free_before, total = torch.cuda.mem_get_info() if cuda else (0, 0)
    began = time.time()
    tool = generate(args.tool_seed)
    tools = [generate(seed) for seed in args.worker_tools] if args.worker_tools else None
    try:
        cfg = pushing_cfg(
            args.panda_xml,
            tool.seed,
            args.num_envs,
            tool=tool,
            task="path",
            path_reward="limit",
            tools=tools,
            geometry_obs=tools is not None,
        )
    except ValueError as error:
        return {"status": f"rejected: {error}"}
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    shape = (args.num_envs, env.action_manager.total_action_dim)
    for _ in range(args.warmup):
        env.step(torch.rand(shape, device=args.device) * 2 - 1)
    if cuda:
        torch.cuda.synchronize()
    built = time.time() - began
    if args.sync_dir:
        (args.sync_dir / f"ready_{args.tool_seed}").touch()
        while not (args.sync_dir / "go").exists():
            time.sleep(0.05)
    start = time.time()
    for _ in range(args.steps):
        env.step(torch.rand(shape, device=args.device) * 2 - 1)
    if cuda:
        torch.cuda.synchronize()
    end = time.time()
    free_after, _ = torch.cuda.mem_get_info() if cuda else (0, 0)
    model = env.sim.mj_model
    return {
        "status": "ok",
        "tool_seed": tool.seed,
        "tools": len(tools) if tools else 1,
        "topology": tool.topology if tools is None else f"{len(tools)} tools",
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


def launch(args, tool_seed, num_envs, sync_dir=None, tools=None):
    """Start one worker; its output goes to a log file (pipes could fill and block it)."""
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.launched += 1
    label = f"tools{len(tools)}" if tools else f"tool{tool_seed}"
    log = args.log_dir / f"worker{args.launched:03d}_{label}_envs{num_envs}.log"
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
        "--device",
        args.device,
    ]
    if sync_dir is not None:
        command += ["--sync-dir", str(sync_dir)]
    if tools:
        command += ["--worker-tools", *map(str, tools)]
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


def run_one(args, tool_seed, num_envs, tools=None):
    return collect(launch(args, tool_seed, num_envs, tools=tools))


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
    parser.add_argument("--envs", type=int, nargs="*", default=[4096, 16384, 32768, 65536])
    parser.add_argument("--tools", type=int, nargs="*", default=[15, 3])
    parser.add_argument("--tool-envs", type=int, default=16384)
    parser.add_argument("--multi-tools", type=int, nargs="*", default=list(range(100, 116)))
    parser.add_argument("--multi-counts", type=int, nargs="*", default=[1, 4, 16])
    parser.add_argument("--multi-envs", type=int, nargs="*", default=[16384, 65536])
    parser.add_argument("--splits", type=int, nargs="*", default=[])
    parser.add_argument("--envs-total", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--ready-timeout", type=float, default=900.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--num-envs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sync-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-tools", type=int, nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print("RESULT " + json.dumps(worker(args)), flush=True)
        return
    if args.out is None or args.out.exists():
        parser.error("--out must name a new file")
    args.log_dir = args.out.parent / f"{args.out.stem}_logs"
    args.launched = 0

    report = {"steps": args.steps, "envs": [], "tools": [], "multi": [], "splits": []}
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
    for k in args.multi_counts:
        for num_envs in args.multi_envs:
            if num_envs % k:
                print(f"multi {k} tools x {num_envs} envs: envs not divisible; skipped")
                continue
            tools = args.multi_tools[:k]
            # K = 1 is the single-tool task with the first tool, as a reference.
            result = run_one(args, tools[0], num_envs, tools=tools if k > 1 else None)
            result["requested_tools"] = tools
            report["multi"].append(result)
            show(f"multi {k:2d} tools x {num_envs:6d} envs", result)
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
