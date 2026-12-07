"""How well do the policies push other objects than the training disk? (protocol v11)

Reads a summary JSON of summarize_path_evals.py --out with the protocol v11 arms'
evaluations on the protocol paths, normal and under the object probes
(``probes.OBJECTS``: another size, mass, friction or shape). The policies observe
only the object's centre, so a changed object can be noticed only through how it
moves.

Per arm and probe, the change in success from the same checkpoints' normal
evaluation is taken per training seed (paired), averaged over the test tools
evaluated under the probe (a tool whose start would touch a larger object is left
out, for the normal evaluation too), with a 95 % bootstrap interval over seeds. A
group's change (size, physics, shape) is the mean of its probes' per-seed changes.

The memory question compares ``memory_pointnet`` with the shape-only control
``pointnet64_xyz`` (same 256-tool bank, no memory): its change minus the control's,
per probe and group, with a 95 % bootstrap interval resampling each policy's seeds.

Read-outs fixed before the runs: an object change hurts an arm if the interval of
its change lies below zero. The memory helps with an unannounced object if
``memory_pointnet``'s change minus the control's is positive with the interval
excluding zero; the shape group is the primary test (a box or prism turns when
pushed off-centre, which a disk cannot), size and physics are reported alongside.
v10's arm against v5's ``memory_pointnet`` is descriptive only (another tool bank
and training).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

GROUP = re.compile(r"^(?P<setting>.+) model_999(?: probe-(?P<probe>\S+))? on tool(?P<tool>\d+)$")


def arm_of(setting: str, arms: dict[str, str]) -> str | None:
    """The protocol v11 arm of a run setting (``<arm setting>_<bank hash>``), else None."""
    for arm, prefix in arms.items():
        if re.fullmatch(re.escape(prefix) + r"_[0-9a-f]+", setting):
            return arm
    return None


def per_seed_both(entry: dict) -> dict[int, float]:
    """Success per seed over both path types."""
    return {s: (a + b) / 2 for s, a, b in zip(entry["seeds"], entry["straight"]["success_per_seed"],
                                               entry["curve"]["success_per_seed"])}  # fmt: skip


def collect(groups: dict, arms: dict[str, str], probes) -> dict:
    """{arm: {probe or None: {tool: {seed: success}}}} for the normal and object evaluations."""
    data: dict = {}
    for label, entry in groups.items():
        m = GROUP.match(label)
        if not m or not (arm := arm_of(m["setting"], arms)):
            continue
        probe = m["probe"]
        if probe is not None and probe not in probes:
            continue
        data.setdefault(arm, {}).setdefault(probe, {})[int(m["tool"])] = per_seed_both(entry)
    return data


def probe_change(arm_data: dict, probe: str, tools) -> tuple[list, list, np.ndarray, np.ndarray]:
    """Tools, seeds, and per-seed mean normal and probed success over the tools evaluated
    both normally and under ``probe`` (on every common seed)."""
    normal, probed = arm_data.get(None, {}), arm_data.get(probe, {})
    tools = [t for t in tools if t in normal and t in probed]
    if not tools:
        return [], [], np.array([]), np.array([])
    seeds = sorted(set.intersection(*(set(normal[t]) & set(probed[t]) for t in tools)))
    n = np.array([np.mean([normal[t][s] for t in tools]) for s in seeds])
    p = np.array([np.mean([probed[t][s] for t in tools]) for s in seeds])
    return tools, seeds, n, p


def group_change(changes: dict, members) -> tuple[list[int], np.ndarray] | None:
    """Seeds and the per-seed mean change over a group's probes (all present), else None."""
    if not all(m in changes for m in members):
        return None
    seeds = sorted(set.intersection(*(set(changes[m]["seeds"]) for m in members)))
    rows = [[changes[m]["per_seed"][changes[m]["seeds"].index(s)] for s in seeds] for m in members]
    return seeds, np.mean(rows, axis=0)


def fmt(d: dict) -> str:
    return (f"{d['difference'] * 100:+6.1f} [{d['low'] * 100:+.1f}, {d['high'] * 100:+.1f}]"
            + (" *" if d["excludes_zero"] else ""))  # fmt: skip


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("summary", type=Path, help="summarize_path_evals.py --out JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from summarize_path_evals import bootstrap_difference, bootstrap_paired_difference

    from effector_geometry.probes import OBJECT_GROUPS, OBJECT_PROBES
    from effector_geometry.protocol import OBJECT_ARMS, OBJECT_EVAL_TOOLS, OBJECT_MEMORY_PAIR

    summary = json.loads(args.summary.read_text())
    groups = summary["groups"] if "groups" in summary else summary
    data = collect(groups, OBJECT_ARMS, OBJECT_PROBES)
    if not data:
        parser.error("No protocol v11 arm found in the summary")
    report: dict = {"changes": {}, "groups": {}, "memory": {}, "v10_vs_v5": {}}
    per_seed: dict = {}
    print("Change in success from the normal evaluation (points, both path types, paired by "
          "seed, 95 % bootstrap; * excludes zero)\n")  # fmt: skip
    print(f"{'arm':<46s}{'probe':<19s}{'tools':>6s}{'normal':>8s}{'probed':>8s}   change")
    for arm in OBJECT_ARMS:
        for probe in OBJECT_PROBES:
            tools, seeds, normal, probed = probe_change(data.get(arm, {}), probe, OBJECT_EVAL_TOOLS)
            if not seeds:
                continue
            d = bootstrap_paired_difference(probed, normal)
            left_out = sorted(set(OBJECT_EVAL_TOOLS) - set(tools))
            report["changes"].setdefault(arm, {})[probe] = {
                "tools": len(tools), "left_out": left_out, "seeds": seeds,
                "normal": float(normal.mean()), "probed": float(probed.mean()), **d}  # fmt: skip
            per_seed.setdefault(arm, {})[probe] = {
                "seeds": seeds,
                "per_seed": (probed - normal).tolist(),
            }
            print(
                f"{arm:<46s}{probe:<19s}{len(tools):>6d}{normal.mean() * 100:>7.1f}%"
                f"{probed.mean() * 100:>7.1f}%   {fmt(d)}"
            )
        print()

    print("Mean change per group of probes:")
    for arm in OBJECT_ARMS:
        for name, members in OBJECT_GROUPS.items():
            g = group_change(per_seed.get(arm, {}), members)
            if g is None:
                continue
            d = bootstrap_paired_difference(g[1], np.zeros_like(g[1]))
            report["groups"].setdefault(arm, {})[name] = {"seeds": g[0], **d}
            print(f"  {arm:<46s}{name:<9s}{fmt(d)}")

    first, control = OBJECT_MEMORY_PAIR
    print(f"\nMemory question: {first}'s change minus {control}'s (95 % bootstrap over each "
          "policy's seeds):")  # fmt: skip
    a, b = per_seed.get(first, {}), per_seed.get(control, {})
    for probe in OBJECT_PROBES:
        if probe in a and probe in b:
            d = bootstrap_difference(a[probe]["per_seed"], b[probe]["per_seed"])
            report["memory"][probe] = d
            print(f"  {probe:<19s}{fmt(d)}")
    for name, members in OBJECT_GROUPS.items():
        ga, gb = group_change(a, members), group_change(b, members)
        if ga is not None and gb is not None:
            d = bootstrap_difference(ga[1], gb[1])
            report["memory"][f"group {name}"] = d
            print(f"  group {name:<13s}{fmt(d)}")

    v10 = "memory_pointnet, stretched, critic+curriculum"
    if v10 in per_seed and first in per_seed:
        print(f"\nDescriptive: {v10}'s change minus v5 {first}'s:")
        for name, members in OBJECT_GROUPS.items():
            ga, gb = group_change(per_seed[v10], members), group_change(per_seed[first], members)
            if ga is not None and gb is not None:
                d = bootstrap_difference(ga[1], gb[1])
                report["v10_vs_v5"][name] = d
                print(f"  group {name:<13s}{fmt(d)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
