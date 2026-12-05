"""When does a recurrent policy's memory hold the tool's shape? (protocol v6)

Reads the hidden states that evaluate_path.py --save-hidden saved (one evaluation
folder per checkpoint and tool; every ``HIDDEN_EVERY`` steps for the first
episodes of each path type) and asks, at each saved time, how well a linear model
recovers each shape descriptor of the tool (``descriptors.tool_descriptors``:
length, lever arm, tip offset, tip width, mass) from the LSTM's hidden state.

- Ridge regression on standardized inputs, cross-validated across tools: the
  tools are split into ``--folds`` groups, and every prediction is made by a model
  that never saw that tool. The score is the out-of-fold R^2 (1: the descriptor is
  read off exactly; 0: no better than its mean).
- The same model from the observed state alone (what the policy sees at that
  step, the PointNet cloud left out) is the baseline: the memory adds what the
  hidden state holds beyond it.

Each checkpoint (training seed) is scored on its own; tables give the mean and
spread over seeds. For memory, rising R^2 shows the shape being inferred from the
interaction; memory_pointnet reads the shape code from the first step, so its
curve is the ceiling a told policy reaches.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

STEP_S = 0.02
TARGETS = ("length", "lever_arm", "tip_offset", "tip_width", "mass")
SHOWN_TIMES = (0.0, 0.2, 0.6, 1.0, 2.0, 4.0, 9.8)


def ridge_cv_r2(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, alpha: float,
                seed: int = 0) -> float:  # fmt: skip
    """Out-of-fold R^2 of ridge regression, folds split by group (tool)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    unique = np.unique(groups)
    if len(unique) < folds:
        raise ValueError(f"{len(unique)} tools cannot form {folds} folds")
    order = np.random.default_rng(seed).permutation(unique)
    fold_of = {g: i % folds for i, g in enumerate(order)}
    fold = np.array([fold_of[g] for g in groups])
    predicted = np.empty_like(y)
    for k in range(folds):
        train, test = fold != k, fold == k
        mean, std = x[train].mean(axis=0), x[train].std(axis=0)
        std[std < 1e-8] = 1.0
        xt = (x[train] - mean) / std
        y_mean = y[train].mean()
        gram = xt.T @ xt + alpha * np.eye(x.shape[1])
        weights = np.linalg.solve(gram, xt.T @ (y[train] - y_mean))
        predicted[test] = ((x[test] - mean) / std) @ weights + y_mean
    total = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - predicted) ** 2).sum() / total) if total > 0 else float("nan")


def load_folder(folder: Path):
    """(policy, tool, seed, hidden (S, E, H), state (S, E, D), steps) of one evaluation."""
    from analyze_traces import SEED, policy_name

    report = json.loads((folder / "results.json").read_text())
    hidden, state = [], []
    for family in ("straight", "curve"):
        data = np.load(folder / f"{family}_hidden.npz")
        hidden.append(data["hidden"].astype(np.float32))
        state.append(data["state"].astype(np.float32))
        steps = data["steps"]
    seed = int(SEED.search(Path(report["checkpoint"]).parent.name).group(1))
    return (policy_name(report), int(report["tool_seed"]), seed,
            np.concatenate(hidden, axis=1), np.concatenate(state, axis=1), steps)  # fmt: skip


def score_checkpoint(runs, descriptors, folds, alpha):
    """R^2 curves {source: {target: [per time]}} for one checkpoint's runs over tools.

    ``runs``: (tool, hidden (S, E, H), state (S, E, D), steps) per tool.
    """
    steps = runs[0][3]
    hidden = np.concatenate([r[1] for r in runs], axis=1)  # (S, episodes, H)
    state = np.concatenate([r[2] for r in runs], axis=1)
    groups = np.concatenate([np.full(r[1].shape[1], r[0]) for r in runs])
    curves = {"hidden": {}, "state": {}}
    for target in TARGETS:
        y = np.array([descriptors[g][target] for g in groups])
        for source, x in (("hidden", hidden), ("state", state)):
            curves[source][target] = [
                ridge_cv_r2(x[s], y, groups, folds, alpha) for s in range(len(steps))
            ]
    return steps, curves


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", nargs="+", help="Evaluation folders, or glob patterns")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=10.0, help="Ridge penalty")
    parser.add_argument("--out", type=Path, required=True, help="JSON with every curve")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from effector_geometry.descriptors import tool_descriptors
    from effector_geometry.protocol import protocol_tool

    folders = sorted({Path(f) for pattern in args.folders for f in glob.glob(pattern)})
    folders = [f for f in folders if (f / "curve_hidden.npz").is_file()]
    if not folders:
        parser.error("No evaluation folders with saved hidden states")
    checkpoints = {}
    for folder in folders:
        policy, tool, seed, hidden, state, steps = load_folder(folder)
        # Latest evaluation per policy, seed and tool (folders sort by time stamp).
        checkpoints.setdefault((policy, seed), {})[tool] = (tool, hidden, state, steps)
    tools = sorted({t for runs in checkpoints.values() for t in runs})
    descriptors = {t: tool_descriptors(protocol_tool(t)) for t in tools}

    report = {"folds": args.folds, "alpha": args.alpha, "policies": {}}
    for (policy, seed), runs in sorted(checkpoints.items()):
        steps, curves = score_checkpoint(list(runs.values()), descriptors, args.folds, args.alpha)
        entry = report["policies"].setdefault(policy, {"times_s": (steps * STEP_S).tolist(),
                                                       "seeds": {}})  # fmt: skip
        entry["seeds"][seed] = {"tools": len(runs), **curves}

    print("Out-of-fold R^2 of each shape descriptor from the hidden state (from the observed")
    print("state alone in brackets); mean over seeds, cross-validated across tools.\n")
    for policy, entry in report["policies"].items():
        times = np.array(entry["times_s"])
        shown = [int(np.abs(times - t).argmin()) for t in SHOWN_TIMES]
        seeds = entry["seeds"]
        print(f"== {policy} ({len(seeds)} seeds, {max(s['tools'] for s in seeds.values())} tools)")
        print(f"{'time (s)':<12s}" + "".join(f"{times[i]:>16.1f}" for i in shown))
        entry["mean"] = {}
        for target in TARGETS:
            h = np.mean([seeds[s]["hidden"][target] for s in seeds], axis=0)
            o = np.mean([seeds[s]["state"][target] for s in seeds], axis=0)
            entry["mean"][target] = {"hidden": h.tolist(), "state": o.tolist()}
            print(f"{target:<12s}" + "".join(f"{h[i]:>8.2f} ({o[i]:+.2f})" for i in shown))
        print()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Curves written to {args.out}")


if __name__ == "__main__":
    main()
