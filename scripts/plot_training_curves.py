"""Training curves per policy from the training logs (outputs/ucloud_logs/train_*.log).

Reads RSL-RL's console log of each run (its "Run name" and, per "Learning
iteration", the logged metrics), groups runs by policy (blind, memory, geometry,
from the run name) and plots a metric (default Metrics/goal/path_success, the
success rule on training episodes, contact-start episodes included) as mean and
standard deviation over seeds. It also prints, per policy, the metric in three
100-iteration windows and how many seeds were still rising over the last 200
iterations, to show whether the training budget was enough.
"""

import argparse
import glob
import re
from pathlib import Path

import numpy as np

RUN = re.compile(r"Run name: (\S+)")
ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
RISING = 0.03  # gain over the last 200 iterations that counts as still rising
# Run-name tags of the training options from protocol v10, v13 and v16.
STEP4_TAGS = (("_pc_", "critic"), ("_tc_", "curriculum"), ("_vo_", "varied objects"),
              ("_vp_", "varied paths"))  # fmt: skip


def policy_of(run: str) -> str:
    if "_lstm_pointnet64_xyz_" in run:
        return "memory_pointnet"
    if "_lstm_" in run:
        return "memory+geometry" if "_geo_" in run else "memory"
    return "geometry" if "_geo_" in run else "blind"


def arm_of(run: str) -> str:
    """Policy and training bank of a run, e.g. "memory_pointnet, stretched 256" (--by-bank)."""
    policy = policy_of(run)
    if policy == "geometry" and "_pointnet64_xyz_" in run:
        policy = "pointnet64_xyz"
    m = re.search(r"_tools(\d+)_", run)
    if m is None:
        return policy
    bank = f"stretched {m[1]}" if "stretch" in run else f"{m[1]} tools"
    parts = [name for tag, name in STEP4_TAGS if tag in run]
    return f"{policy}, {bank}" + (f", {'+'.join(parts)}" if parts else "")


def read_logs(paths, metric, pattern=None):
    """{run name: {iteration: value}} from RSL-RL console logs."""
    value = re.compile(re.escape(metric) + r": (-?[0-9.]+)")
    curves = {}
    for path in paths:
        run = iteration = None
        for line in open(path, encoding="utf-8", errors="replace"):
            if m := RUN.search(line):
                run = m.group(1)
            elif m := ITERATION.search(line):
                iteration = int(m.group(1))
            elif (m := value.search(line)) and run and iteration is not None:
                if pattern is None or re.search(pattern, run):
                    curves.setdefault(run, {})[iteration] = float(m.group(1))
    return curves


def window(curve, start, stop):
    values = [v for k, v in curve.items() if start <= k < stop]
    return float(np.mean(values)) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("logs", nargs="+", help="Training logs or glob patterns")
    parser.add_argument("--metric", default="Metrics/goal/path_success")
    parser.add_argument("--runs", help="Only runs whose name matches this regular expression")
    parser.add_argument("--smooth", type=int, default=20, help="Moving average, iterations")
    parser.add_argument("--plot", type=Path, help="PNG of the curves")
    parser.add_argument("--by-bank", action="store_true",
                        help="group runs by policy and training bank (e.g. 'memory_pointnet, "
                        "256 tools'), not by policy alone")  # fmt: skip
    args = parser.parse_args()
    if args.plot is not None and args.plot.exists():
        parser.error(f"Refusing to overwrite: {args.plot}")
    paths = sorted({p for pattern in args.logs for p in glob.glob(pattern)})
    curves = read_logs(paths, args.metric, args.runs)
    if not curves:
        parser.error("No training curves found in these logs")
    by_policy = {}
    label = arm_of if args.by_bank else policy_of
    for run, curve in curves.items():
        by_policy.setdefault(label(run), []).append(curve)
    last = max(max(c) for c in curves.values()) + 1
    width = max(16, max(len(p) for p in by_policy) + 2)

    print(f"{args.metric}, mean over seeds; windows of 100 iterations")
    print(f"{'policy':<{width}s}{'seeds':>6s}{'400-499':>9s}{'700-799':>9s}"
          f"{'last 100':>10s}{'gain, last 200':>16s}{'still rising':>14s}")
    for policy, members in by_policy.items():
        early = [window(c, 400, 500) for c in members]
        mid = [window(c, last - 300, last - 200) for c in members]
        end = [window(c, last - 100, last) for c in members]
        rising = sum(e - m > RISING for e, m in zip(end, mid))
        print(f"{policy:<{width}s}{len(members):6d}{np.mean(early):9.3f}{np.mean(mid):9.3f}"
              f"{np.mean(end):10.3f}{np.mean(end) - np.mean(mid):+16.3f}"
              f"{f'{rising}/{len(members)}':>14s}")

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colours = {"blind": "#7f7f7f", "memory": "#1f77b4", "geometry": "#d62728",
                   "memory+geometry": "#9467bd"}
        fig, ax = plt.subplots(figsize=(9.6, 3.8))
        kernel = np.ones(args.smooth) / args.smooth
        for policy, members in by_policy.items():
            table = np.array([[c.get(i, np.nan) for i in range(last)] for c in members])
            mean, std = np.nanmean(table, axis=0), np.nanstd(table, axis=0)
            mean, std = (np.convolve(x, kernel, mode="valid") for x in (mean, std))
            x = np.arange(len(mean)) + args.smooth - 1
            # tab20 for the per-bank arms: ten default colours repeat beyond ten arms.
            colour = colours.get(policy, plt.cm.tab20(list(by_policy).index(policy) % 20))
            ax.plot(x, mean * 100, color=colour, label=f"{policy} ({len(members)} seeds)")
            ax.fill_between(x, (mean - std) * 100, (mean + std) * 100, color=colour, alpha=0.2)
        ax.set_xlabel("PPO iteration")
        ax.set_ylabel("training success (%)")
        ax.set_title("Training success, mean ± sd over seeds", fontsize=10)
        ax.grid(alpha=0.3)
        # Beside the axes, so the legend does not cover the curves.
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150)
        print(f"Plot written to {args.plot}")


if __name__ == "__main__":
    main()
