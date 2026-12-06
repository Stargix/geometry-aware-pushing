"""How far do the policies get with tools unlike the training ones? (protocol v12)

Reads a summary JSON of summarize_path_evals.py --out with the protocol v12 evaluations
(``NOVEL_ARMS`` on ``NOVEL_EVAL_TOOLS``) and reports, for both path types together:

- success per arm and tool group (mean and sd over training seeds) and per family;
- per arm, each new group minus the control group. The two groups hold different tools,
  so the 95 % bootstrap interval resamples the training seeds (the same for both groups)
  and the tools of each group;
- ``NOVEL_COMPARISON``, v10's best policy minus the policy it improved on, on all new
  tools without the control: 95 % bootstrap over each arm's seeds, as in v10, and with
  the tools resampled as well;
- with --novelty (tool_novelty.py), the rank correlation between a tool's success and
  its shape distance from the training tools (descriptive).

Read-outs fixed before the runs: a group is harder than the control for an arm if that
interval lies below zero. v10's gain holds on unlike tools if the planned (seeds)
interval lies above zero; it is called robust only if the seeds-and-tools interval does
too. Everything else is descriptive. A missing evaluation is an error, not a gap.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def tables(groups: dict, arms: dict, tools, seeds) -> dict:
    """{arm: (tools x seeds) success, both path types}; every entry must be present."""
    from analyze_object_probe import collect

    data = collect(groups, arms, ())
    out = {}
    for arm in arms:
        cells = data.get(arm, {}).get(None, {})
        missing = [(t, s) for t in tools for s in seeds if s not in cells.get(t, {})]
        if missing:
            raise ValueError(f"{arm}: {len(missing)} evaluations missing, e.g. {missing[:3]}")
        out[arm] = np.array([[cells[t][s] for s in seeds] for t in tools])
    return out


def group_drop(group: np.ndarray, control: np.ndarray, samples=10000, seed=0) -> dict:
    """Mean of ``group`` minus ``control`` (tools x seeds tables of the same checkpoints)."""
    rng = np.random.default_rng(seed)
    draws = np.empty(samples)
    n = group.shape[1]
    for i in range(samples):
        s = rng.integers(0, n, n)
        a = group[rng.integers(0, len(group), len(group))][:, s]
        b = control[rng.integers(0, len(control), len(control))][:, s]
        draws[i] = a.mean() - b.mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(group.mean() - control.mean()), "low": float(low),
            "high": float(high), "excludes_zero": bool(low > 0 or high < 0)}  # fmt: skip


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("summary", type=Path, help="summarize_path_evals.py --out JSON")
    parser.add_argument("--novelty", type=Path, help="tool_novelty.py JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from analyze_object_probe import fmt
    from scipy.stats import spearmanr
    from summarize_path_evals import bootstrap_difference, bootstrap_difference_tools, spread

    from effector_geometry.protocol import (
        NOVEL_ARMS,
        NOVEL_COMPARISON,
        NOVEL_EVAL_TOOLS,
        NOVEL_GROUPS,
        NOVEL_SEEDS,
        NOVEL_TOOLS,
        protocol_tool,
    )

    summary = json.loads(args.summary.read_text())
    table = tables(summary.get("groups", summary), NOVEL_ARMS, NOVEL_EVAL_TOOLS, NOVEL_SEEDS)
    row = {tool: i for i, tool in enumerate(NOVEL_EVAL_TOOLS)}

    def part(arm, tools):
        return table[arm][[row[t] for t in tools]]

    report = {"groups": {k: list(v) for k, v in NOVEL_GROUPS.items()}, "seeds": list(NOVEL_SEEDS),
              "success": {}, "families": {}, "drop": {}}  # fmt: skip
    print("Success per group of tools (%, mean +/- sd over seeds, both path types)\n")
    print(f"{'arm':<16s}" + "".join(f"{g:>18s}" for g in NOVEL_GROUPS))
    for arm in NOVEL_ARMS:
        cells = {g: spread(part(arm, t).mean(axis=0)) for g, t in NOVEL_GROUPS.items()}
        report["success"][arm] = cells
        print(f"{arm:<16s}" + "".join(f"{100 * c['mean']:>11.1f} +/-{100 * c['std']:4.1f}"
                                      for c in cells.values()))  # fmt: skip

    print("\nPer family (%):")
    print(f"{'arm':<16s}" + "".join(f"{f:>10s}" for f in NOVEL_TOOLS))
    for arm in NOVEL_ARMS:
        cells = {f: float(part(arm, t).mean()) for f, t in NOVEL_TOOLS.items()}
        report["families"][arm] = cells
        print(f"{arm:<16s}" + "".join(f"{100 * c:>10.1f}" for c in cells.values()))

    print(
        "\nNew group minus control (points, 95 % bootstrap over seeds and tools; * excludes zero)"
    )
    for arm in NOVEL_ARMS:
        report["drop"][arm] = {}
        for group, tools in NOVEL_GROUPS.items():
            if group == "Control":
                continue
            d = group_drop(part(arm, tools), part(arm, NOVEL_GROUPS["Control"]))
            report["drop"][arm][group] = d
            print(f"  {arm:<16s}{group:<16s}{fmt(d)}")

    first, second = NOVEL_COMPARISON
    unlike = [t for g, tools in NOVEL_GROUPS.items() if g != "Control" for t in tools]
    print(f"\n{first} minus {second} (points, 95 % bootstrap over seeds | over seeds and tools)")
    report["comparison"] = {}
    for name, tools in {f"all {len(unlike)} new tools": unlike, **NOVEL_GROUPS}.items():
        a, b = part(first, tools), part(second, tools)
        planned = bootstrap_difference(a.mean(axis=0), b.mean(axis=0))
        both = bootstrap_difference_tools(a, b)
        report["comparison"][name] = {"seeds": planned, "seeds_and_tools": both}
        tag = "  <- planned" if tools is unlike else ""
        print(f"  {name:<18s}{fmt(planned)} | [{100 * both['low']:+.1f}, "
              f"{100 * both['high']:+.1f}]{tag}")  # fmt: skip

    print("\nSuccess per tool (%, mean over seeds):")
    print(f"{'tool':<32s}" + "".join(f"{a:>16s}" for a in NOVEL_ARMS))
    report["per_tool"] = {}
    for tool in NOVEL_EVAL_TOOLS:
        cells = {arm: float(table[arm][row[tool]].mean()) for arm in NOVEL_ARMS}
        name = protocol_tool(tool).topology
        report["per_tool"][tool] = {"name": name, **cells}
        print(f"{tool} {name:<27s}" + "".join(f"{100 * c:>16.1f}" for c in cells.values()))

    if args.novelty:
        distance = json.loads(args.novelty.read_text())
        x = [distance[str(t)] for t in NOVEL_EVAL_TOOLS]
        report["novelty"] = {}
        print("\nRank correlation of a tool's success with its distance from the training tools:")
        for arm in NOVEL_ARMS:
            rho, p = spearmanr(x, table[arm].mean(axis=1))
            report["novelty"][arm] = {"rho": float(rho), "p": float(p)}
            print(f"  {arm:<16s}rho {rho:+.2f} (p = {p:.3f}, {len(x)} tools)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
