"""Figures and an animation of the study results from the saved evaluations.

Reads the evaluation folders of evaluate_path.py (results.json and the disk
traces) and writes, into ``--out``:

- ``heldout_per_tool.png``: success per held-out tool for each policy (mean and
  standard deviation over seeds, both path types), each tool shown above its bar;
- ``trajectories.png``: disk paths of the evaluation episodes for chosen tools
  (rows) and policies (columns), every episode drawn in its path's frame (start at
  the origin, end on the x axis, bend upwards), coloured by outcome;
- ``disk_motion.gif``: the same episodes as an animation over the 10 s horizon.

For the trajectory plots one training seed per policy and tool is shown: the one
whose success on that tool is closest to the policy's mean over seeds there, so
the picture is typical rather than best or worst. Only measured traces are drawn.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

SEED = re.compile(r"_seed(\d+)$")
POLICIES = ("blind", "memory", "geometry")
COLOURS = {"blind": "#7f7f7f", "memory": "#1f77b4", "geometry": "#d62728"}
OUTCOME_COLOURS = {"success": "#2ca02c", "failure": "#d62728"}


def policy_name(report):
    # The protocol v3 and later policies are labelled as in analyze_traces.py, so
    # they are never counted as the geometry MLP or the v3 RMA students.
    policy = str(report.get("policy"))
    checkpoint = str(report.get("checkpoint", ""))
    if policy in ("rma", "rma_tcn"):
        return f"{policy}_xyz" if "_pointnet64_xyz_" in checkpoint else policy
    if policy == "lstm_pointnet64_xyz":
        return "memory_pointnet"
    if policy not in ("None", "mlp", "lstm"):
        return policy
    if policy == "lstm":
        return "memory+geometry" if report.get("geometry_obs") else "memory"
    if report.get("geometry_obs"):
        return "geometry_aug" if "_geo_aug_" in checkpoint else "geometry"
    return "blind"


def index_evaluations(patterns, scenarios):
    """{(policy, tool, seed): folder}, latest evaluation per key."""
    found = {}
    for folder in sorted({Path(f) for p in patterns for f in glob.glob(p)}):
        results = folder / "results.json"
        if not results.is_file():
            continue
        report = json.loads(results.read_text())
        if Path(report["scenarios"]).name != scenarios or not report.get("checkpoint"):
            continue
        if report.get("probe"):
            continue  # Diagnostic probes (protocol v4) are not the policy's normal behaviour.
        seed = int(SEED.search(Path(report["checkpoint"]).parent.name).group(1))
        found[(policy_name(report), int(report["tool_seed"]), seed)] = folder
    return found


def success_of(folder):
    report = json.loads((folder / "results.json").read_text())
    return float(np.mean([s for f in report["families"].values() for s in f["success"]]))


def path_frame(points, trace):
    """Express a path and a disk trace in the path's frame (start 0, end on +x, bend up)."""
    start, end = points[0], points[-1]
    u = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    rotation = np.array([[u[0], u[1]], [-u[1], u[0]]])
    p, t = (points - start) @ rotation.T, (trace - start) @ rotation.T
    if p[len(p) // 2, 1] < 0:  # mirror so every curve bends upwards
        p[:, 1] *= -1
        t[:, 1] *= -1
    return p, t


def representative(index, policy, tool):
    """The seed whose success on ``tool`` is closest to the policy's mean there."""
    seeds = {s: success_of(f) for (p, t, s), f in index.items() if p == policy and t == tool}
    if not seeds:
        return None
    mean = np.mean(list(seeds.values()))
    return min(seeds, key=lambda s: (abs(seeds[s] - mean), s))


def episodes(folder, family, count):
    data = np.load(folder / f"{family}_traces.npz")
    report = json.loads((folder / "results.json").read_text())
    success = report["families"][family]["success"]
    out = []
    for e in range(min(count, data["path"].shape[0])):
        p, t = path_frame(data["path"][e], data["trace"][:, e])
        out.append((p, t, bool(success[e])))
    return out


def tool_thumbnail(seed, folder):
    """A MuJoCo render of the tool (cached as PNG)."""
    from effector_geometry import generate
    from effector_geometry.preview import render

    path = folder / f"tool{seed}.png"
    if not path.exists():
        render(generate(seed), path, width=240, height=240)
    from PIL import Image

    return np.asarray(Image.open(path))


def plot_held_out(index, tools, out, cache):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5.2))
    width = 0.26
    policies = [p for p in POLICIES if any(k[0] == p for k in index)]
    for i, policy in enumerate(policies):
        means, stds = [], []
        for tool in tools:
            values = [success_of(f) * 100 for (p, t, _), f in index.items()
                      if p == policy and t == tool]
            means.append(np.mean(values) if values else np.nan)
            stds.append(np.std(values, ddof=1) if len(values) > 1 else 0.0)
        x = np.arange(len(tools)) + (i - (len(policies) - 1) / 2) * width
        ax.bar(x, means, width, yerr=stds, capsize=2, color=COLOURS[policy],
               label=policy, error_kw={"lw": 0.8, "alpha": 0.6})
    ax.set_xticks(np.arange(len(tools)), [f"tool {t}" for t in tools])
    ax.set_ylabel("success (%), mean ± sd over seeds")
    ax.set_ylim(0, 135)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.set_title("Held-out tools: success per tool (both path types)", fontsize=11)
    for i, tool in enumerate(tools):
        image = tool_thumbnail(tool, cache)
        inset = ax.inset_axes([i - 0.45, 104, 0.9, 30], transform=ax.transData)
        inset.imshow(image)
        inset.axis("off")
    fig.tight_layout()
    fig.savefig(out / "heldout_per_tool.png", dpi=150)
    plt.close(fig)


def chosen_episodes(index, tools, family, count):
    grid = {}
    for tool in tools:
        for policy in POLICIES:
            seed = representative(index, policy, tool)
            if seed is not None:
                grid[(tool, policy)] = (seed, episodes(index[(policy, tool, seed)], family, count))
    return grid


def style_axis(ax, path):
    ax.plot(path[:, 0] * 100, path[:, 1] * 100, color="k", lw=1.2, ls="--", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(-4, 20)
    ax.set_ylim(-7, 9)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)


def plot_trajectories(index, tools, family, count, out):
    import matplotlib.pyplot as plt

    grid = chosen_episodes(index, tools, family, count)
    fig, axes = plt.subplots(len(tools), len(POLICIES), figsize=(10, 2.5 * len(tools)),
                             squeeze=False)
    for r, tool in enumerate(tools):
        for c, policy in enumerate(POLICIES):
            ax = axes[r][c]
            if (tool, policy) not in grid:
                ax.axis("off")
                continue
            seed, eps = grid[(tool, policy)]
            for p, t, ok in eps:
                ax.plot(t[:, 0] * 100, t[:, 1] * 100, lw=0.9, alpha=0.7,
                        color=OUTCOME_COLOURS["success" if ok else "failure"])
            style_axis(ax, eps[0][0] if family == "straight" else np.median(
                np.stack([p for p, _, _ in eps]), axis=0))
            wins = sum(ok for _, _, ok in eps)
            ax.set_title(f"tool {tool} · {policy} (seed {seed}): {wins}/{len(eps)} succeed",
                         fontsize=8.5, color=COLOURS[policy])
            if c == 0:
                ax.set_ylabel("across path (cm)", fontsize=8)
            if r == len(tools) - 1:
                ax.set_xlabel("along path (cm)", fontsize=8)
    fig.suptitle(f"Disk paths, first {count} {family} evaluation paths (dashed: typical "
                 "reference; green success, red failure)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=150)
    plt.close(fig)


def animate(index, tools, family, count, out, every=5):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    grid = chosen_episodes(index, tools, family, count)
    steps = max(t.shape[0] for _, eps in grid.values() for _, t, _ in eps)
    frames = []
    fig, axes = plt.subplots(len(tools), len(POLICIES), figsize=(9, 2.3 * len(tools)),
                             squeeze=False, dpi=80)
    for k in range(every, steps + 1, every):
        for r, tool in enumerate(tools):
            for c, policy in enumerate(POLICIES):
                ax = axes[r][c]
                ax.clear()
                if (tool, policy) not in grid:
                    ax.axis("off")
                    continue
                seed, eps = grid[(tool, policy)]
                for p, t, ok in eps:
                    colour = OUTCOME_COLOURS["success" if ok else "failure"]
                    ax.plot(t[:k, 0] * 100, t[:k, 1] * 100, lw=0.8, alpha=0.6, color=colour)
                    ax.plot(t[k - 1, 0] * 100, t[k - 1, 1] * 100, "o", ms=2.5, color=colour)
                style_axis(ax, np.median(np.stack([p for p, _, _ in eps]), axis=0))
                ax.set_title(f"tool {tool} · {policy}", fontsize=9, color=COLOURS[policy])
        fig.suptitle(f"t = {k * 0.02:4.1f} s   (green: episode ends in success, red: failure)",
                     fontsize=9)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    frames[0].save(out / "disk_motion.gif", save_all=True, append_images=frames[1:],
                   duration=100, loop=0)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", nargs="+", help="Evaluation folders, or glob patterns")
    parser.add_argument("--scenarios", default="path_eval_seed2002_n128.json")
    parser.add_argument("--tools", type=int, nargs="+", default=[203, 206],
                        help="Tools for the trajectory plots and the animation")
    parser.add_argument("--family", choices=("straight", "curve"), default="curve")
    parser.add_argument("--episodes", type=int, default=24, help="Episodes per panel")
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--no-animation", action="store_true")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    from effector_geometry.protocol import HELD_OUT_TOOLS

    index = index_evaluations(args.folders, args.scenarios)
    if not index:
        parser.error("No evaluations found for these inputs")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "tools"
    cache.mkdir(exist_ok=True)
    plot_held_out(index, list(HELD_OUT_TOOLS), args.out, cache)
    print(f"Wrote {args.out / 'heldout_per_tool.png'}")
    plot_trajectories(index, args.tools, args.family, args.episodes, args.out)
    print(f"Wrote {args.out / 'trajectories.png'}")
    if not args.no_animation:
        animate(index, args.tools, args.family, args.episodes, args.out)
        print(f"Wrote {args.out / 'disk_motion.gif'}")


if __name__ == "__main__":
    main()
