"""Why episodes fail, per training arm and tool set.

Reads evaluate_path.py's results (``results.json``: per episode success, maximum
cross-track error and the share of checkpoints reached) and classifies every
episode, as the protocol v4 failure breakdown did:

- success;
- near-miss: all checkpoints reached, at most 3.0 cm off the path (just past the
  2.5 cm limit);
- 2.5-3.5 cm, other: off the path by 2.5-3.5 cm and not a near-miss;
- off the path by more than 3.5 cm;
- short: never more than 2.5 cm off the path, but a checkpoint missed (the disk was
  lost or stopped);
- no stable finish: every checkpoint reached within the limit, but the disk did not
  settle at the end.

Arms are told apart by policy and training bank (the checkpoint's run name: 16,
64, 256 or 1,024 tools, or the stretched 256-tool bank); probes are left out, and
the latest evaluation per arm, tool and seed is used. Shares are averaged over a
set's tools per seed, then over seeds. A set's failures dominated by near-misses
point to tracking precision (critic, path curriculum); failures far off the path or
short point to the tool (protocol v4: on hammers and hooks, losing the disk).
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

CATEGORIES = ("success", "near_miss", "off_2p5_3p5", "off_path", "short", "no_stable_finish")
LABELS = {
    "success": "success",
    "near_miss": "near-miss",
    "off_2p5_3p5": "2.5-3.5 cm",
    "off_path": "> 3.5 cm",
    "short": "short",
    "no_stable_finish": "no finish",
}
LIMIT, NEAR, FAR = 0.025, 0.030, 0.035  # m
SEED = re.compile(r"_seed(\d+)$")
BANK = re.compile(r"_tools(\d+)_")
# Run-name tags of the training options from protocol v10, v13 and v16.
STEP4_TAGS = (("_pc_", "critic"), ("_tc_", "curriculum"), ("_vo_", "varied objects"),
              ("_vp_", "varied paths"))  # fmt: skip


def category(success: bool, cross_track: float, completion: float) -> str:
    """One episode's category from the success rule's outcome and its measures."""
    if success:
        return "success"
    if cross_track > LIMIT:
        if completion >= 1.0 and cross_track <= NEAR:
            return "near_miss"
        return "off_2p5_3p5" if cross_track <= FAR else "off_path"
    return "no_stable_finish" if completion >= 1.0 else "short"


def arm_of(report: dict) -> str:
    """Policy and training bank of an evaluation, e.g. "memory_pointnet, stretched 256"."""
    from analyze_traces import policy_name

    run = Path(report["checkpoint"]).parent.name
    m = BANK.search(run)
    if m is None:
        return f"{policy_name(report)}, 16 tools"
    bank = f"stretched {m[1]}" if "stretch" in run else f"{m[1]} tools"
    return f"{policy_name(report)}, {bank}{step4_variant(run)}"


def step4_variant(run: str) -> str:
    """", critic+curriculum" etc. for runs with these training options, else ""."""
    parts = [name for tag, name in STEP4_TAGS if tag in run]
    return f", {'+'.join(parts)}" if parts else ""


def shares(report: dict) -> dict[str, float]:
    """Share of each category over an evaluation's episodes (both path types)."""
    counts = dict.fromkeys(CATEGORIES, 0)
    for family in report["families"].values():
        for ok, cross, done in zip(family["success"], family["max_cross_track_m"],
                                   family["completion"]):  # fmt: skip
            counts[category(bool(ok), float(cross), float(done))] += 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def table(rows: list[dict], tools) -> dict | None:
    """Mean over seeds of the per-seed mean over ``tools`` of each category's share."""
    present = [r for r in rows if r["tool"] in set(tools)]
    if not present:
        return None
    per_seed = []
    for seed in sorted({r["seed"] for r in present}):
        of_seed = [r for r in present if r["seed"] == seed]
        per_seed.append({k: np.mean([r["shares"][k] for r in of_seed]) for k in CATEGORIES})
    out = {k: float(np.mean([s[k] for s in per_seed])) for k in CATEGORIES}
    failed = 1.0 - out["success"]
    out["near_miss_of_failures"] = out["near_miss"] / failed if failed > 0 else float("nan")
    return out | {"seeds": len(per_seed), "tools": len({r["tool"] for r in present})}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", help="Evaluation folders, or glob patterns")
    parser.add_argument("--scenarios", default="path_eval_seed2002_n128.json",
                        help="Only evaluations on this scenario file")  # fmt: skip
    parser.add_argument("--arms", help="Only arms whose label matches this regular expression")
    parser.add_argument("--out", type=Path, help="All tables as JSON")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from effector_geometry.protocol import (
        CONFIRMATION_TOOL_SETS,
        SCALING_OUT_OF_RANGE_TOOLS,
        TOOL_SETS,
    )

    folders = sorted({Path(f) for pattern in args.folders for f in glob.glob(pattern)})
    latest = {}
    for folder in folders:  # folders sort by time stamp: later ones replace earlier
        path = folder / "results.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        if report.get("probe") or Path(report["scenarios"]).name != args.scenarios:
            continue
        if not report.get("checkpoint") or "max_cross_track_m" not in next(
            iter(report["families"].values())
        ):
            continue
        arm = arm_of(report)
        if args.arms and not re.search(args.arms, arm):
            continue
        seed = int(SEED.search(Path(report["checkpoint"]).parent.name)[1])
        tool = int(report["tool_seed"])
        latest[(arm, tool, seed)] = {"arm": arm, "tool": tool, "seed": seed,
                                     "shares": shares(report)}  # fmt: skip
    if not latest:
        parser.error("No evaluations found for these inputs")
    rows = list(latest.values())
    sets = {name: members for name, members in (TOOL_SETS | CONFIRMATION_TOOL_SETS).items()}
    sets["out of range (14)"] = SCALING_OUT_OF_RANGE_TOOLS
    sets["all 48 test tools"] = tuple(t for name, m in sets.items() if name != "training tools"
                                      and not name.startswith("out of range") for t in m)  # fmt: skip

    print("Shares of all episodes (%), mean over seeds of per-seed means over the set's tools;")
    print("near/fail: near-misses as a share of the failures.\n")
    header = "".join(f"{LABELS[k]:>11s}" for k in CATEGORIES)
    report_out = {}
    for arm in sorted({r["arm"] for r in rows}):
        of_arm = [r for r in rows if r["arm"] == arm]
        print(f"== {arm}")
        print(f"{'set':<34s}{'n':>3s}{header}{'near/fail':>11s}")
        for name, members in sets.items():
            t = table(of_arm, members)
            if t is None:
                continue
            report_out.setdefault(arm, {})[name] = t
            cells = "".join(f"{t[k] * 100:11.1f}" for k in CATEGORIES)
            print(f"{name:<34s}{t['seeds']:3d}{cells}{t['near_miss_of_failures'] * 100:11.0f}")
        print()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report_out, indent=2) + "\n")
        print(f"Tables written to {args.out}")


if __name__ == "__main__":
    main()
