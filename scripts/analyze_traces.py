"""How the policies push: when they engage the disk and where along the path they err.

The protocol's "how" analysis (README, Evaluation protocol). From the disk traces
saved by evaluate_path.py (one evaluation folder per checkpoint and tool), every
episode gives:

- engage: time until the disk has moved 5 mm from its start (s); a policy that
  has to find the tool's reach by touching should take longer on unusual tools;
- worst at: where along the path (fraction of its length, by the disk's progress)
  the largest cross-track error occurred;
- early and late error: the largest cross-track error before the first
  checkpoint (progress below a quarter of the path) and after it.

A policy that infers the tool from contact should err early and then recover
(worst error in the first quarter, late error small); one that cannot should err
throughout. Episodes in which the disk never moved count for success and engage
(as never) but not for the error measures.

The "why": each episode's outcome (``outcome``: success, never moved, stopped
short, left the path, no stable finish), as shares per checkpoint in the CSV;
``analyze_tools.py`` reads that CSV for the per-tool analysis.

Each measure is averaged over a checkpoint's episodes (both path types), then
reported per policy and tool as mean over training seeds, next to success, and
per policy and tool set (held-out, training). ``--out`` writes one CSV row per
policy, tool and seed.
"""

import argparse
import csv
import glob
import json
import math
import re
from pathlib import Path

import numpy as np

STEP_DT = 0.02  # task step: 0.005 s x decimation 4
MOVE_THRESHOLD = 0.005  # m the disk must move to count as engaged
FIRST_CHECKPOINT = 0.25  # fraction of the path at the first checkpoint
SEED = re.compile(r"_seed(\d+)$")
FAMILIES = ("straight", "curve")


def policy_name(report: dict) -> str:
    """The protocol's policy label of an evaluation (blind, memory, rma, geometry, pointnet).

    The PointNet ablations keep their policy name (pointnet64, pointnet64_xyz). A
    geometry MLP trained on resampled points ("_geo_aug_" in its checkpoint's run
    name) is "geometry_aug"; it is evaluated like the geometry MLP. The memory LSTM
    with the pointnet64_xyz encoder is "memory_pointnet", and RMA students of a
    pointnet64_xyz teacher are "rma_xyz" and "rma_tcn_xyz".
    """
    policy = str(report.get("policy"))
    checkpoint = str(report.get("checkpoint", ""))
    if policy in ("rma", "rma_tcn"):
        return f"{policy}_xyz" if "_pointnet64_xyz_" in checkpoint else policy
    if policy == "lstm_pointnet64_xyz":
        return "memory_pointnet"
    if policy.startswith("pointnet"):
        return policy
    if policy == "lstm":
        return "memory+geometry" if report.get("geometry_obs") else "memory"
    if report.get("geometry_obs"):
        return "geometry_aug" if "_geo_aug_" in checkpoint else "geometry"
    return "blind"


def project(positions: np.ndarray, path: np.ndarray):
    """Arc length and cross-track distance of positions (T, 2) on a polyline (N, 2)."""
    start, segment = path[:-1], path[1:] - path[:-1]
    lengths = np.linalg.norm(segment, axis=-1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    offset = positions[:, None, :] - start[None]
    t = np.clip((offset * segment).sum(-1) / np.maximum(lengths**2, 1e-12), 0.0, 1.0)
    closest = start[None] + t[..., None] * segment[None]
    distance = np.linalg.norm(positions[:, None, :] - closest, axis=-1)
    index = distance.argmin(axis=1)
    rows = np.arange(len(positions))
    arc = cumulative[index] + t[rows, index] * lengths[index]
    return arc, distance[rows, index], cumulative[-1]


def episode_measures(
    trace: np.ndarray, path: np.ndarray, latent_error: np.ndarray | None = None
) -> dict:
    """Measures of one episode from its disk trace (T, 2), path (N, 2), and optional RMA error."""
    moved = np.linalg.norm(trace - trace[0], axis=-1) >= MOVE_THRESHOLD
    lat_t0 = float(latent_error[0]) if latent_error is not None else math.nan
    if not moved.any():
        lat_pre = float(latent_error[-1]) if latent_error is not None else math.nan
        return {
            "engaged": False,
            "engage_s": math.nan,
            "worst_fraction": math.nan,
            "early_error": math.nan,
            "late_error": math.nan,
            "latent_t0": lat_t0,
            "latent_pre_contact": lat_pre,
            "latent_post_contact": math.nan,
        }
    engage_idx = int(moved.argmax())
    arc, cross, total = project(trace, path)
    fraction = arc / total
    worst = int(cross.argmax())
    early = fraction < FIRST_CHECKPOINT
    lat_pre = (
        float(latent_error[max(0, engage_idx - 1)]) if latent_error is not None else math.nan
    )
    lat_post = float(latent_error[engage_idx:].mean()) if latent_error is not None else math.nan
    return {
        "engaged": True,
        "engage_s": (engage_idx + 1) * STEP_DT,
        "worst_fraction": float(fraction[worst]),
        "early_error": float(cross[early].max()) if early.any() else 0.0,
        "late_error": float(cross[~early].max()) if (~early).any() else 0.0,
        "latent_t0": lat_t0,
        "latent_pre_contact": lat_pre,
        "latent_post_contact": lat_post,
    }


OUTCOMES = ("success", "never_moved", "stopped_short", "left_path", "no_stable_finish")


def outcome(reason: str, engaged: bool) -> str:
    """Why an episode ended as it did, from the success rule's reason and the trace.

    Failures by the rule's first unmet condition: the disk left the path (cross-track
    beyond 2.5 cm), stopped short of a checkpoint, or reached the end but did not
    stay there. Episodes in which the disk never moved 5 mm are counted apart from
    stopping short, since the policy never pushed.
    """
    if reason == "success":
        return "success"
    if reason.startswith("cross-track"):
        return "left_path"
    if reason.startswith("checkpoints"):
        return "stopped_short" if engaged else "never_moved"
    if reason == "no stable finish":
        return "no_stable_finish"
    raise ValueError(f"Unknown failure reason: {reason!r}")


def checkpoint_measures(folder: Path) -> dict:
    """Averages over one evaluation folder's episodes (both path types)."""
    report = json.loads((folder / "results.json").read_text())
    episodes, success, outcomes = [], [], []
    for family in FAMILIES:
        data = np.load(folder / f"{family}_traces.npz")
        trace, paths = data["trace"], data["path"]  # (T, E, 2), (E, N, 2)
        lat_err = data["latent_error"] if "latent_error" in data else None
        measures = [
            episode_measures(
                trace[:, e], paths[e], lat_err[:, e] if lat_err is not None else None
            )
            for e in range(paths.shape[0])
        ]
        episodes += measures
        success += report["families"][family]["success"]
        reasons = report["families"][family].get("reasons")
        if reasons is not None:
            outcomes += [outcome(r, m["engaged"]) for r, m in zip(reasons, measures)]
    engaged = [e for e in episodes if e["engaged"]]
    def mean(key):
        return float(np.mean([e[key] for e in engaged])) if engaged else math.nan

    def all_mean(key):
        vals = [e[key] for e in episodes if not math.isnan(e[key])]
        return float(np.mean(vals)) if vals else math.nan

    return {
        "policy": policy_name(report),
        "tool": int(report["tool_seed"]),
        "seed": int(SEED.search(Path(report["checkpoint"]).parent.name).group(1)),
        "scenarios": Path(report["scenarios"]).name,
        "success": float(np.mean(success)),
        "engaged": len(engaged) / len(episodes),
        "engage_s": mean("engage_s"),
        "worst_in_first_quarter": (
            float(np.mean([e["worst_fraction"] < FIRST_CHECKPOINT for e in engaged]))
            if engaged else math.nan
        ),
        "early_error_cm": mean("early_error") * 100,
        "late_error_cm": mean("late_error") * 100,
        "latent_t0": all_mean("latent_t0"),
        "latent_pre_contact": all_mean("latent_pre_contact"),
        "latent_post_contact": mean("latent_post_contact"),
        **{
            f"share_{name}": (outcomes.count(name) / len(outcomes) if outcomes else math.nan)
            for name in OUTCOMES
        },
    }


COLUMNS = ("success", "engaged", "engage_s", "worst_in_first_quarter", "early_error_cm",
           "late_error_cm")


def nan_mean(values):
    """Mean ignoring NaN (measures undefined when the disk never moved); NaN if none."""
    values = [v for v in values if not math.isnan(v)]
    return float(np.mean(values)) if values else math.nan


def over_seeds(rows):
    """Mean of each measure over seeds (NaN-aware), with the number of seeds."""
    return {"seeds": len(rows), **{key: nan_mean([r[key] for r in rows]) for key in COLUMNS}}


def format_row(label, stats):
    return (f"{label:<26s} {stats['seeds']:3d} {stats['success'] * 100:6.1f} "
            f"{stats['engaged'] * 100:6.0f} {stats['engage_s']:7.2f} "
            f"{stats['worst_in_first_quarter'] * 100:7.0f} {stats['early_error_cm']:7.2f} "
            f"{stats['late_error_cm']:6.2f}")


HEADER = ("{:<26s} {:>3s} {:>6s} {:>6s} {:>7s} {:>7s} {:>7s} {:>6s}".format(
    "", "n", "succ%", "eng%", "eng s", "worst<Q", "early", "late"))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", nargs="+", help="Evaluation folders, or glob patterns")
    parser.add_argument("--scenarios", default="path_eval_seed2002_n128.json",
                        help="Only evaluations on this scenario file")
    parser.add_argument("--out", type=Path, help="CSV with one row per policy, tool and seed")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    folders = sorted({Path(f) for pattern in args.folders for f in glob.glob(pattern)})
    rows = []
    for folder in folders:
        if not (folder / "results.json").is_file() or not (folder / "curve_traces.npz").is_file():
            continue
        if json.loads((folder / "results.json").read_text()).get("probe"):
            continue  # Diagnostic probes (protocol v4) are not the policy's normal behaviour.
        row = checkpoint_measures(folder)
        if row["scenarios"] == args.scenarios:
            rows.append(row)
    if not rows:
        parser.error("No evaluations with traces found for these inputs")
    # Latest evaluation per policy, tool and seed (folders sort by time stamp).
    latest = {(r["policy"], r["tool"], r["seed"]): r for r in rows}
    rows = sorted(latest.values(), key=lambda r: (r["policy"], r["tool"], r["seed"]))

    from effector_geometry.protocol import TOOL_SETS

    order = ("blind", "memory", "rma", "rma_tcn", "geometry", "geometry_aug", "pointnet")
    present = {r["policy"] for r in rows}
    policies = [p for p in order if p in present] + sorted(present - set(order))
    print("succ%: success; eng%: episodes where the disk moved; eng s: time to move it 5 mm;")
    print("worst<Q: % of those whose worst cross-track error came before the first checkpoint;")
    print("early/late: mean largest cross-track error (cm) before/after the first checkpoint.")
    print("Means over seeds of per-checkpoint means over 256 episodes.\n")
    for name, tools in TOOL_SETS.items():
        print(f"== {name}")
        print(HEADER)
        for policy in policies:
            members = [r for r in rows if r["policy"] == policy and r["tool"] in tools]
            if not members:
                continue
            # Per seed, average over the set's tools first, then over seeds.
            per_seed = []
            for seed in sorted({r["seed"] for r in members}):
                of_seed = [r for r in members if r["seed"] == seed]
                per_seed.append({k: nan_mean([r[k] for r in of_seed]) for k in COLUMNS})
            print(format_row(policy, over_seeds(per_seed)))
        print()
    print("== per tool")
    print(HEADER)
    for tool in sorted({r["tool"] for r in rows}):
        for policy in policies:
            members = [r for r in rows if r["policy"] == policy and r["tool"] == tool]
            if members:
                print(format_row(f"tool {tool} {policy}", over_seeds(members)))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nRows written to {args.out}")


if __name__ == "__main__":
    main()
