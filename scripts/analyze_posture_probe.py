"""Does a policy recognise its tool from the start posture? (protocol v7 and v8)

Reads a summary JSON of summarize_path_evals.py --out (the 256-tool runs' evaluations
on the protocol paths, normal and under the posture JSON's probe: ``start_shared``,
or v8's ``start_shared_in_range``, whose start lies within the training starts and
which leaves out the tools that need a higher one) and the JSON of
shared_start_posture.py. Per policy and tool, the probe's success minus the normal
success is taken per training seed; tools are then averaged within each subset:

- all test tools evaluated under the probe;
- tools that start in the standard posture: they now start where only the longest
  probe tool normally starts, so a policy reading the length from the start is
  misled most here;
- tools whose own start is raised: misled less, by how far the shared start sits
  above their own (nothing for the longest tool);
- each test set.

Each change has a 95 % bootstrap interval over seeds (paired: the same
checkpoints). The shared start is also higher than these tools are used to, so
part of any loss is the unfamiliar start. The control is pointnet64_xyz, told the
length by its point cloud and without memory to carry the start along: a policy
that read the tool from its start loses more than the control. Those differences
of changes are given with a 95 % bootstrap interval resampling each policy's seeds.
Per tool, the difference (seed mean) is also set against the extra lift (Spearman,
permutation p): reading the start predicts larger losses the higher above its own
start a tool begins.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

def group_pattern(probe: str) -> re.Pattern:
    """Summary group labels of the normal evaluation and of ``probe``, per tool."""
    return re.compile(
        rf"^(?P<setting>.+) model_999(?P<probe> probe-{probe})? on tool(?P<tool>\d+)$"
    )


POLICIES = {
    "geo_lstm_pointnet64_xyz": "memory_pointnet",
    "geo_pointnet64_xyz": "pointnet64_xyz",
    "lstm": "memory",
}
CONTROL = "pointnet64_xyz"


def policy_of(setting: str) -> str | None:
    """The policy of a 256-tool natural-bank run setting, else None."""
    if "_tools256_" not in setting or setting.startswith("stretch"):
        return None
    m = re.search(r"cs0\.5_(?P<frag>.+?)_ent", setting)
    return POLICIES.get(m["frag"]) if m else None


def per_seed_both(entry: dict) -> dict[int, float]:
    """Success per seed over both path types."""
    return {s: (a + b) / 2 for s, a, b in zip(entry["seeds"], entry["straight"]["success_per_seed"],
                                               entry["curve"]["success_per_seed"])}  # fmt: skip


def changes(groups: dict, probe: str = "start_shared") -> dict:
    """{policy: {tool: {seed: (normal, probed)}}} from summary groups."""
    pattern = group_pattern(probe)
    table: dict = {}
    for label, entry in groups.items():
        m = pattern.match(label)
        if not m or not (policy := policy_of(m["setting"])):
            continue
        kind = "probed" if m["probe"] else "normal"
        tool = table.setdefault(policy, {}).setdefault(int(m["tool"]), {})
        for seed, v in per_seed_both(entry).items():
            tool.setdefault(seed, {})[kind] = v
    return {p: {t: {s: (v["normal"], v["probed"]) for s, v in seeds.items() if len(v) == 2}
                for t, seeds in tools.items()} for p, tools in table.items()}  # fmt: skip


def subset_change(data: dict, tools) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Seeds and per-seed mean normal and probed success over ``tools`` (those present)."""
    tools = [t for t in tools if t in data and data[t]]
    if not tools:
        return [], np.array([]), np.array([])
    seeds = sorted(set.intersection(*(set(data[t]) for t in tools)))
    normal = np.array([np.mean([data[t][s][0] for t in tools]) for s in seeds])
    probed = np.array([np.mean([data[t][s][1] for t in tools]) for s in seeds])
    return seeds, normal, probed


def beyond_control(data: dict, policy: str, extra: dict[int, float]) -> tuple[list, list]:
    """Per tool: the extra lift and the policy's change minus the control's (seed means)."""
    def change(tool_data):
        return np.mean([p - n for n, p in tool_data.values()])

    tools = sorted(t for t in extra if data[policy].get(t) and data[CONTROL].get(t))
    beyond = [change(data[policy][t]) - change(data[CONTROL][t]) for t in tools]
    return [extra[t] for t in tools], beyond


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path, help="summarize_path_evals.py --out JSON")
    parser.add_argument("--posture", type=Path, required=True, help="shared_start_posture.py JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from analyze_tools import spearman
    from summarize_path_evals import bootstrap_difference, bootstrap_paired_difference

    from effector_geometry.protocol import CONFIRMATION_TOOL_SETS, POSTURE_EVAL_TOOLS, TOOL_SETS

    summary = json.loads(args.summary.read_text())
    groups = summary["groups"] if "tool_sets" in summary else summary  # as summarize writes it
    posture = json.loads(args.posture.read_text())
    raised = set(posture["own_start_raised"])
    probe = posture.get("probe", "start_shared")  # v7 JSONs name no probe
    data = changes(groups, probe)
    if not data:
        parser.error(f"No 256-tool evaluations under {probe} in the summary")
    tested = sorted({t for p in data.values() for t, s in p.items() if s} & set(POSTURE_EVAL_TOOLS))
    subsets = {"all test tools": tested,
               "own start standard": [t for t in tested if t not in raised],
               "own start raised": [t for t in tested if t in raised]}  # fmt: skip
    for name, members in {**TOOL_SETS, **CONFIRMATION_TOOL_SETS}.items():
        if name != "training tools":
            subsets[name] = [t for t in tested if t in members]
    print(f"Shared start: mount {posture['lift_m'] * 100:.1f} cm above the standard posture "
          f"(training tools: at most {posture['training_max_lift_m'] * 100:.1f} cm); "
          f"{len(subsets['own start raised'])} of {len(tested)} test tools normally "
          "start raised.")  # fmt: skip
    excluded = sorted(set(posture.get("excluded", ())) & set(POSTURE_EVAL_TOOLS))
    if excluded:
        print(f"Not evaluated (need a higher start than {probe} allows): {excluded}")
    print()
    print(f"{'policy':<17s}{'tools':<36s}{'n':>4s}{'normal':>9s}{'shared':>9s}   change [95 % CI]")
    report = {"probe": probe, "lift_m": posture["lift_m"],
              "training_max_lift_m": posture["training_max_lift_m"], "excluded": excluded,
              "subsets": subsets, "changes": {}, "vs_control": {}, "extra_lift": {}}  # fmt: skip
    per_policy = {}
    for policy in ("memory_pointnet", "pointnet64_xyz", "memory"):
        if policy not in data:
            continue
        for name, members in subsets.items():
            seeds, normal, probed = subset_change(data[policy], members)
            if not seeds:
                continue
            diff = bootstrap_paired_difference(probed, normal)
            per_policy.setdefault(policy, {})[name] = probed - normal
            report["changes"].setdefault(policy, {})[name] = {
                "tools": len([t for t in members if t in data[policy]]), "seeds": seeds,
                "normal": float(normal.mean()), "probed": float(probed.mean()), **diff}  # fmt: skip
            print(f"{policy:<17s}{name:<36s}{len(members):>4d}{normal.mean() * 100:>8.1f}%"
                  f"{probed.mean() * 100:>8.1f}%   {diff['difference'] * 100:+6.1f} "
                  f"[{diff['low'] * 100:+.1f}, {diff['high'] * 100:+.1f}]")  # fmt: skip
    if CONTROL in per_policy:
        print(f"\nChange minus the control's change ({CONTROL}), 95 % bootstrap over seeds:")
        for policy in ("memory_pointnet", "memory"):
            for name in ("all test tools", "own start standard", "own start raised"):
                if name in per_policy.get(policy, {}) and name in per_policy[CONTROL]:
                    d = bootstrap_difference(per_policy[policy][name], per_policy[CONTROL][name])
                    report["vs_control"].setdefault(policy, {})[name] = d
                    print(f"  {policy:<17s}{name:<22s}{d['difference'] * 100:+6.1f} "
                          f"[{d['low'] * 100:+.1f}, {d['high'] * 100:+.1f}]")
        extra = {t["seed"]: t["extra_lift_m"] for t in posture["tools"] if t["seed"] in tested}
        print("\nPer tool, change beyond the control against the extra lift (Spearman):")
        for policy in ("memory_pointnet", "memory"):
            if policy not in data:
                continue
            x, y = beyond_control(data, policy, extra)
            rho, p = spearman(x, y)
            report["extra_lift"][policy] = {"tools": len(x), "rho": rho, "p": p}
            print(f"  {policy:<17s}rho {rho:+.2f} (p = {p:.3f}, {len(x)} tools)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
