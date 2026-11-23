"""Summarize path-tracking evaluations over training seeds.

Reads the results.json files written by evaluate_path.py, keeps those for one
scenario file, and groups them by training setting: the run name without its
date and seed, plus the checkpoint file, any non-default evaluation action
limit (--clip-actions) and, for multi-tool checkpoints (evaluated with
--mesh-parts), the evaluation tool. For each group and path type it
reports success as the mean and standard deviation over seeds, the range, and
the per-seed values, together with the median cross-track error and the
completion. Single episodes are not repeatable on the GPU, so compare groups by
these seed statistics, not by individual seeds or cases.

A seed whose mean completion over both path types is below --stalled is listed
as stalled (the policy never learned to push); it is still included in the
statistics. When a seed was evaluated more than once on the same scenario
file, the latest evaluation is used.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

FAMILIES = ("straight", "curve")
# Optional "YYYY-MM-DD_hh-mm-ss_" prefix added by the runner, then the setting and seed.
RUN_NAME = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_)?(?P<setting>.+)_seed(?P<seed>\d+)$"
)


def clip_tag(report):
    """Evaluations with a different action limit are a separate group."""
    clip = report.get("clip_actions", 1.0)
    return "" if clip == 1.0 else f" clip{clip:g}"


def tool_tag(report):
    """Multi-tool checkpoints are evaluated tool by tool; each tool is its own group."""
    return f" on tool{report['tool_seed']}" if report.get("mesh_parts") else ""


def load(results_files, scenarios=None):
    """Load evaluations, optionally only those run on a given scenario file."""
    evaluations = []
    for path in results_files:
        report = json.loads(Path(path).read_text())
        if scenarios and Path(report["scenarios"]).name != Path(scenarios).name:
            continue
        if not report.get("checkpoint"):
            continue
        checkpoint = Path(report["checkpoint"])
        match = RUN_NAME.match(checkpoint.parent.name)
        if not match:
            raise ValueError(f"Unrecognised run name: {checkpoint.parent.name}")
        evaluations.append(
            {
                "group": f"{match['setting']} {checkpoint.stem}{clip_tag(report)}{tool_tag(report)}",
                "seed": int(match["seed"]),
                "scenarios": Path(report["scenarios"]).name,
                "families": report["families"],
                "file": str(path),
            }
        )
    return evaluations


def summarize(evaluations, stalled=0.2):
    groups = {}
    for evaluation in evaluations:
        groups.setdefault(evaluation["group"], []).append(evaluation)
    summary = {}
    for group, members in sorted(groups.items()):
        # Keep the latest evaluation per seed; folder names end in a timestamp.
        latest = {}
        for member in sorted(members, key=lambda e: Path(e["file"]).parent.name[-15:]):
            latest[member["seed"]] = member
        members = [latest[seed] for seed in sorted(latest)]
        seeds = [m["seed"] for m in members]
        if len({m["scenarios"] for m in members}) != 1:
            raise ValueError(f"{group}: evaluations use different scenario files")
        entry = {
            "seeds": seeds,
            "scenarios": members[0]["scenarios"],
            "replaced_evaluations": len(groups[group]) - len(members),
        }
        completion = np.zeros(len(members))
        for family in FAMILIES:
            data = [m["families"][family] for m in members]
            success = np.array([np.mean(d["success"]) for d in data])
            cross = np.array([np.median(d["max_cross_track_m"]) for d in data])
            done = np.array([np.mean(d["completion"]) for d in data])
            completion += done / len(FAMILIES)
            entry[family] = {
                "cases": len(data[0]["success"]),
                "success_mean": float(success.mean()),
                "success_std": float(success.std(ddof=1)) if len(success) > 1 else 0.0,
                "success_min": float(success.min()),
                "success_max": float(success.max()),
                "success_per_seed": success.tolist(),
                "median_cross_track_m": float(np.mean(cross)),
                "completion_mean": float(done.mean()),
            }
        entry["stalled_seeds"] = [s for s, c in zip(seeds, completion) if c < stalled]
        summary[group] = entry
    return summary


def print_table(summary):
    print(
        "group | seeds | path type | success mean +/- sd [min-max] | per seed | "
        "median cross-track | completion"
    )
    for group, entry in summary.items():
        for family in FAMILIES:
            f = entry[family]
            per_seed = " ".join(f"{v * 100:.0f}" for v in f["success_per_seed"])
            print(
                f"{group} | {len(entry['seeds'])} | {family} ({f['cases']}) | "
                f"{f['success_mean'] * 100:.1f} +/- {f['success_std'] * 100:.1f} % "
                f"[{f['success_min'] * 100:.0f}-{f['success_max'] * 100:.0f}] | {per_seed} | "
                f"{f['median_cross_track_m'] * 100:.2f} cm | {f['completion_mean'] * 100:.0f} %"
            )
        if entry["replaced_evaluations"]:
            print(f"{group}: {entry['replaced_evaluations']} earlier evaluation(s) replaced")
        if entry["stalled_seeds"]:
            print(f"{group}: stalled seeds {entry['stalled_seeds']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "results", nargs="+", type=Path, help="results.json files or evaluation folders"
    )
    parser.add_argument("--scenarios", type=Path, help="Only evaluations on this scenario file")
    parser.add_argument("--stalled", type=float, default=0.2, help="Completion threshold")
    parser.add_argument("--out", type=Path, help="Also write the summary as JSON")
    args = parser.parse_args()
    files = [p / "results.json" if p.is_dir() else p for p in args.results]
    evaluations = load(files, args.scenarios)
    if not evaluations:
        parser.error("No checkpoint evaluations found for these inputs")
    summary = summarize(evaluations, args.stalled)
    print_table(summary)
    if args.out:
        if args.out.exists():
            parser.error(f"Refusing to overwrite: {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Summary written to {args.out}")


if __name__ == "__main__":
    main()
