"""Does a policy read the tool from its start height? (protocol v9)

Reads a summary JSON of summarize_path_evals.py --out with the 256-tool runs'
evaluations on the protocol paths, normal and under the start-offset probes: each
tool whose own start is the standard posture (``protocol.OFFSET_EVAL_TOOLS``)
starts with the mount raised by k cm (``start_raise<k>``) or moved back by k cm at
the same height (``start_back<k>``), k = 3, 6, 9.

Per policy and probe, the change in success from the normal evaluation is taken
per training seed (paired: the same checkpoints), averaged over the tools, with a
95 % bootstrap interval over seeds. Both directions move the start equally far,
but only the height went with the tool in training (a longer tool starts higher),
so the height-specific change is the raise's change minus the move back's of the
same length (paired by seed). The control is pointnet64_xyz, told the tool by its
point cloud and without memory to carry the start along; each recurrent policy's
height-specific change minus the control's has a 95 % bootstrap interval
resampling each policy's seeds.

Read-out fixed before the runs: a policy reads the tool from its start height if
its height-specific change beyond the control, averaged over the three offsets, is
negative with the interval excluding zero, and is larger at 9 cm than at 3 cm. If
the raise costs no more than the move back beyond the control, v8's loss was a
general sensitivity to an unfamiliar start.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

POLICIES = ("memory_pointnet", "pointnet64_xyz", "memory")
CONTROL = "pointnet64_xyz"


def offset_tables(groups: dict, probes, tools) -> dict:
    """{policy: {probe: (seeds, normal, probed)}} over ``tools`` (per-seed means)."""
    from analyze_posture_probe import changes, subset_change

    tables: dict = {}
    for probe in probes:
        for policy, data in changes(groups, probe).items():
            seeds, normal, probed = subset_change(data, tools)
            if seeds:
                tables.setdefault(policy, {})[probe] = (seeds, normal, probed)
    return tables


def height_specific(table: dict, k: int):
    """Seeds and per-seed (raise k change) minus (back k change), or None if either is missing.

    The normal success cancels only on the same tools, so both probes must cover the
    same tools; the caller passes tables built over one tool list.
    """
    up, back = table.get(f"start_raise{k}"), table.get(f"start_back{k}")
    if up is None or back is None:
        return None
    seeds = sorted(set(up[0]) & set(back[0]))
    pick = lambda entry: np.array([entry[2][entry[0].index(s)] for s in seeds])  # noqa: E731
    return seeds, pick(up) - pick(back)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path, help="summarize_path_evals.py --out JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from summarize_path_evals import bootstrap_difference, bootstrap_paired_difference

    from effector_geometry.probes import START_OFFSETS_CM
    from effector_geometry.protocol import OFFSET_EVAL_TOOLS, OFFSET_PROBES

    summary = json.loads(args.summary.read_text())
    groups = summary["groups"] if "tool_sets" in summary else summary
    # Only tools evaluated under every offset probe, so all changes share one tool list.
    from analyze_posture_probe import changes

    covered = set(OFFSET_EVAL_TOOLS)
    for probe in OFFSET_PROBES:
        for data in changes(groups, probe).values():
            covered &= {t for t, seeds in data.items() if seeds}
    tools = sorted(covered)
    if not tools:
        parser.error("No tool is evaluated under every start-offset probe")
    missing = sorted(set(OFFSET_EVAL_TOOLS) - covered)
    tables = offset_tables(groups, OFFSET_PROBES, tools)
    print(f"{len(tools)} test tools whose own start is the standard posture"
          + (f" (not under every probe, left out: {missing})" if missing else "") + "\n")
    print(f"{'policy':<17s}{'probe':<15s}{'normal':>9s}{'probed':>9s}   change [95 % CI]")
    report = {"tools": tools, "missing": missing, "changes": {}, "beyond_control": {},
              "height_specific": {}, "height_beyond_control": {}}  # fmt: skip
    for policy in POLICIES:
        for probe in OFFSET_PROBES:
            if probe not in tables.get(policy, {}):
                continue
            seeds, normal, probed = tables[policy][probe]
            diff = bootstrap_paired_difference(probed, normal)
            report["changes"].setdefault(policy, {})[probe] = {
                "seeds": seeds, "normal": float(normal.mean()), "probed": float(probed.mean()),
                **diff}  # fmt: skip
            print(f"{policy:<17s}{probe:<15s}{normal.mean() * 100:>8.1f}%{probed.mean() * 100:>8.1f}%"
                  f"   {diff['difference'] * 100:+6.1f} [{diff['low'] * 100:+.1f}, "
                  f"{diff['high'] * 100:+.1f}]")  # fmt: skip

    if CONTROL not in tables:
        parser.error(f"No evaluations of the control ({CONTROL}) under the offset probes")
    print(f"\nChange minus the control's change ({CONTROL}), 95 % bootstrap over seeds:")
    for policy in ("memory_pointnet", "memory"):
        for probe in OFFSET_PROBES:
            if probe in tables.get(policy, {}) and probe in tables[CONTROL]:
                own = tables[policy][probe][2] - tables[policy][probe][1]
                ctrl = tables[CONTROL][probe][2] - tables[CONTROL][probe][1]
                d = bootstrap_difference(own, ctrl)
                report["beyond_control"].setdefault(policy, {})[probe] = d
                print(f"  {policy:<17s}{probe:<15s}{d['difference'] * 100:+6.1f} "
                      f"[{d['low'] * 100:+.1f}, {d['high'] * 100:+.1f}]")

    print("\nHeight-specific change (raise k minus move back k, same seeds), and beyond the "
          "control:")  # fmt: skip
    print(f"  {'policy':<17s}{'offset':<10s}{'height-specific':>24s}{'beyond control':>26s}")
    per_policy = {p: height_by_offset(tables.get(p, {}), START_OFFSETS_CM) for p in POLICIES}
    for policy in POLICIES:
        for label, (seeds, values) in per_policy[policy].items():
            own = bootstrap_paired_difference(values, np.zeros_like(values))
            report["height_specific"].setdefault(policy, {})[label] = {"seeds": seeds, **own}
            line = (f"  {policy:<17s}{label:<10s}{own['difference'] * 100:+12.1f} "
                    f"[{own['low'] * 100:+.1f}, {own['high'] * 100:+.1f}]")
            control = per_policy[CONTROL].get(label)
            if policy != CONTROL and control is not None:
                d = bootstrap_difference(values, control[1])  # seeds of two policies: unpaired
                report["height_beyond_control"].setdefault(policy, {})[label] = d
                line += (f"{d['difference'] * 100:+14.1f} [{d['low'] * 100:+.1f}, "
                         f"{d['high'] * 100:+.1f}]")
            print(line)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


def height_by_offset(table: dict, offsets) -> dict:
    """{"<k> cm" | "mean": (seeds, per-seed height-specific change)}; the mean over the
    offsets uses the seeds every offset has."""
    per_k = {f"{k} cm": h for k in offsets if (h := height_specific(table, k)) is not None}
    if len(per_k) == len(offsets):
        common = sorted(set.intersection(*(set(s) for s, _ in per_k.values())))
        rows = [[v[s.index(c)] for c in common] for s, v in per_k.values()]
        per_k["mean"] = (common, np.mean(rows, axis=0))
    return per_k


if __name__ == "__main__":
    main()
