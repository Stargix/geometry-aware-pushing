"""When and why the policies succeed: per-tool results against tool shape.

The protocol's descriptive analysis (README, Evaluation protocol), from the
per-checkpoint CSV of ``analyze_traces.py --out``:

- when: Spearman rank correlation, over all evaluated tools, between each
  policy's per-tool success (mean over seeds) and each shape descriptor
  (``descriptors.tool_descriptors``), with a two-sided permutation p-value; also
  for the memory-minus-geometry difference per tool, i.e. which tools favour
  inferring the tool over being told its shape. Many correlations over 24 tools
  are computed, so these are descriptive: read the strong ones, not single p < 0.05;
- why: how episodes end (success, never moved, stopped short, left the path, no
  stable finish) per policy and tool set, and per tool;
- simulation accuracy: success on the tools the contact check flagged against the
  other tools of the same set.

Optionally plots success against the descriptors (``--plot``) and writes all
tables as JSON (``--out``).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

# Tools with at least one contact-check push differing by more than 1 cm between
# native MuJoCo and MuJoCo Warp (README, Simulation accuracy).
SIM_FLAGGED = (102, 103, 106, 108, 112, 114, 204)
DESCRIPTORS = ("length", "lever_arm", "tip_offset", "tip_width", "mass", "parts", "bends")
OUTCOMES = ("success", "never_moved", "stopped_short", "left_path", "no_stable_finish")
POLICY_ORDER = (
    "blind", "memory", "rma", "rma_tcn", "geometry", "geometry_aug",
    "pointnet", "pointnet64", "pointnet64_xyz", "memory_pointnet", "rma_xyz", "rma_tcn_xyz",
)


def ranks(values) -> np.ndarray:
    """Ranks from 1, ties sharing their average rank."""
    values = np.asarray(values, dtype=float)
    order = values.argsort(kind="stable")
    result = np.empty(len(values))
    result[order] = np.arange(1, len(values) + 1)
    for value in np.unique(values):
        tied = values == value
        result[tied] = result[tied].mean()
    return result


def spearman(x, y, permutations=10000, seed=0):
    """Spearman's rho and a two-sided permutation p-value."""
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan, math.nan
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(permutations)])
    p = float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (permutations + 1))
    return rho, p


def per_tool(rows):
    """{policy: {tool: {measure: mean over seeds}}} from per-checkpoint rows."""
    table = {}
    for row in rows:
        table.setdefault(row["policy"], {}).setdefault(row["tool"], []).append(row)
    keys = ["success"] + [f"share_{o}" for o in OUTCOMES]
    return {
        policy: {
            tool: {k: float(np.nanmean([float(r[k]) for r in members])) for k in keys}
            | {"seeds": len(members)}
            for tool, members in tools.items()
        }
        for policy, tools in table.items()
    }


def load_rows(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["tool"], row["seed"] = int(row["tool"]), int(row["seed"])
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", type=Path, help="Per-checkpoint CSV from analyze_traces.py --out")
    parser.add_argument("--plot", type=Path, help="PNG of success against the descriptors")
    parser.add_argument("--out", type=Path, help="All tables as JSON")
    parser.add_argument("--permutations", type=int, default=10000)
    args = parser.parse_args()
    for path in (args.plot, args.out):
        if path is not None and path.exists():
            parser.error(f"Refusing to overwrite: {path}")

    from effector_geometry.descriptors import tool_descriptors
    from effector_geometry.protocol import TOOL_SETS, protocol_tool

    rows = load_rows(args.csv)
    if "share_success" not in rows[0]:
        parser.error("The CSV has no outcome shares; rerun analyze_traces.py --out")
    table = per_tool(rows)
    policies = [p for p in POLICY_ORDER if p in table] + sorted(set(table) - set(POLICY_ORDER))
    tools = sorted({t for p in table.values() for t in p})
    descriptors = {t: tool_descriptors(protocol_tool(t)) for t in tools}
    tool_set = {t: name for name, members in TOOL_SETS.items() for t in members}
    report = {
        "tools": tools,
        "per_tool": {p: table[p] for p in policies},
        "descriptors": descriptors,
    }

    # When: rank correlations over all tools.
    columns = list(policies)
    if "memory" in table and "geometry" in table:
        columns.append("memory - geometry")

    def success_of(column):
        if column == "memory - geometry":
            return [table["memory"][t]["success"] - table["geometry"][t]["success"] for t in tools]
        return [table[column][t]["success"] for t in tools]

    print(f"== When: Spearman rho of per-tool success with each descriptor ({len(tools)} tools;")
    print("   permutation p in brackets; descriptive, many correlations)")
    print(f"{'descriptor':<11s}" + "".join(f"{c:>22s}" for c in columns))
    correlations = {}
    for name in DESCRIPTORS:
        x = [descriptors[t][name] for t in tools]
        cells = []
        for column in columns:
            rho, p = spearman(x, success_of(column), args.permutations)
            correlations.setdefault(column, {})[name] = {"rho": rho, "p": p}
            cells.append(f"{rho:+.2f} [p={p:.3f}]")
        print(f"{name:<11s}" + "".join(f"{c:>22s}" for c in cells))
    report["correlations"] = correlations

    # Why: outcome shares per policy and tool set (mean over the set's tools).
    print("\n== Why: how episodes end, % (mean over the set's tools and seeds)")
    print(f"{'':<28s}" + "".join(f"{o:>17s}" for o in OUTCOMES))
    why = {}
    for set_name, members in TOOL_SETS.items():
        present = [t for t in members if t in tools]
        if not present:
            continue
        for policy in policies:
            shares = {o: float(np.mean([table[policy][t][f"share_{o}"] for t in present]))
                      for o in OUTCOMES}
            why.setdefault(set_name, {})[policy] = shares
            print(f"{policy + ' ' + set_name:<28s}"
                  + "".join(f"{shares[o] * 100:17.1f}" for o in OUTCOMES))
    report["why"] = why

    print("\n== Why, per tool: success / never moved / stopped short / left path /"
          " no stable finish, %")
    print(f"{'tool':<6s}{'set':<16s}{'length':>7s}{'tip-off':>8s}  " + "".join(
        f"{p:>28s}" for p in policies))
    for t in tools:
        d = descriptors[t]
        cells = []
        for p in policies:
            s = table[p][t]
            cells.append("/".join(f"{s[f'share_{o}'] * 100:.0f}" for o in OUTCOMES))
        print(f"{t:<6d}{tool_set.get(t, '-'):<16s}{d['length'] * 100:7.1f}"
              f"{d['tip_offset'] * 100:8.1f}  " + "".join(f"{c:>28s}" for c in cells))

    # Simulation accuracy: flagged tools against the rest of their set.
    print("\n== Simulation accuracy: success on contact-check flagged tools"
          " vs the rest of the set, %")
    accuracy = {}
    for set_name, members in TOOL_SETS.items():
        flagged = [t for t in members if t in tools and t in SIM_FLAGGED]
        other = [t for t in members if t in tools and t not in SIM_FLAGGED]
        if not flagged or not other:
            continue
        for policy in policies:
            a = float(np.mean([table[policy][t]["success"] for t in flagged]))
            b = float(np.mean([table[policy][t]["success"] for t in other]))
            accuracy.setdefault(set_name, {})[policy] = {"flagged": a, "other": b}
            print(f"{policy + ' ' + set_name:<28s} flagged {flagged}: {a * 100:5.1f}   "
                  f"other ({len(other)} tools): {b * 100:5.1f}")
    report["simulation_accuracy"] = accuracy

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shown = ("length", "tip_offset", "lever_arm", "mass")
        fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 3.6), sharey=True)
        colours = {"blind": "#7f7f7f", "memory": "#1f77b4", "geometry": "#d62728"}
        for ax, name in zip(axes, shown):
            scale = 1000 if name == "mass" else 100
            for p in policies:
                for marker, set_name in (("o", "training tools"), ("^", "held-out tools")):
                    ts = [t for t in tools if tool_set.get(t) == set_name]
                    ax.scatter([descriptors[t][name] * scale for t in ts],
                               [table[p][t]["success"] * 100 for t in ts],
                               marker=marker, color=colours.get(p, "k"), alpha=0.8, s=28,
                               label=f"{p}, {set_name.split()[0]}")
            unit = "g" if name == "mass" else "cm"
            ax.set_xlabel(f"{name.replace('_', ' ')} ({unit})")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("success (%), mean over seeds")
        axes[-1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150)
        print(f"\nPlot written to {args.plot}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Tables written to {args.out}")


if __name__ == "__main__":
    main()
