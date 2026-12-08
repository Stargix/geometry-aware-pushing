"""Does training on varied disks help with other objects, and does memory? (protocol v13)

Reads a summary JSON of summarize_path_evals.py --out with the protocol v13 arms'
evaluations on the protocol paths, normally (the standard disk) and under v11's
object probes. "one disk" is v10's best policy, trained on the standard disk only.

Success is averaged per training seed over both path types and the test tools
evaluated under the probe by every arm (a tool whose start would touch a larger
object is left out everywhere), then over the probes of a set: the "seen kinds" (size,
mass and friction, at the ends of the training ranges) and the "new shapes" (square,
rectangle and hexagon, which no policy was trained on).

Read-outs fixed before the runs, each with a 95 % bootstrap interval resampling each
arm's seeds:

1. Varied training helps with the kinds of object it was trained on if "varied,
   memory" minus "one disk" on the seen kinds is above zero, and it carries over to
   new shapes if the same difference on the new shapes is above zero.
2. It costs on the standard disk if that difference on the normal evaluation is below
   zero.
3. Memory helps with an unannounced object if the change from the standard disk to the
   seen kinds is better for "varied, memory" than for "varied, no memory" (v11's
   measure, where the answer was no). The change, not the success, because memory also
   helps with the tool. The new shapes are reported alongside.

Everything else is descriptive.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def common_tools(data: dict, arms, probe: str | None, tools) -> list[int]:
    """The tools every arm was evaluated on, normally and under ``probe``."""
    needed = [data[arm].get(p, {}) for arm in arms for p in (None, probe)]
    return [t for t in tools if all(t in table for table in needed)]


def per_seed(table: dict, tools, seeds) -> np.ndarray:
    """Each seed's mean success over ``tools``."""
    return np.array([np.mean([table[t][s] for t in tools]) for s in seeds])


def condition_tables(data: dict, arms, probes, tools, seeds) -> dict:
    """{probe: {"tools": n, arm: {"normal": per seed, "probed": per seed}}}, same tools per arm."""
    tables = {}
    for probe in probes:
        shared = common_tools(data, arms, probe, tools)
        if not shared:
            raise ValueError(f"No tool was evaluated under {probe} by every arm")
        tables[probe] = {"tools": len(shared)} | {
            arm: {"normal": per_seed(data[arm][None], shared, seeds),
                  "probed": per_seed(data[arm][probe], shared, seeds)}
            for arm in arms
        }  # fmt: skip
    return tables


def set_mean(tables: dict, arm: str, probes, key: str) -> np.ndarray:
    """Per-seed mean over a set's probes of the arm's "probed" or "normal" success."""
    return np.mean([tables[p][arm][key] for p in probes], axis=0)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("summary", type=Path, help="summarize_path_evals.py --out JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from analyze_object_probe import collect, fmt
    from summarize_path_evals import bootstrap_difference

    from effector_geometry.protocol import (
        OBJECT_PROBE_NAMES,
        VARIED_ARMS,
        VARIED_COMPARISON,
        VARIED_EVAL_TOOLS,
        VARIED_MEMORY_PAIR,
        VARIED_PROBE_SETS,
        VARIED_SEEDS,
    )

    summary = json.loads(args.summary.read_text())
    groups = summary["groups"] if "groups" in summary else summary
    data = collect(groups, VARIED_ARMS, OBJECT_PROBE_NAMES)
    arms, seeds = list(VARIED_ARMS), list(VARIED_SEEDS)
    missing = [a for a in arms if a not in data or None not in data[a]]
    if missing:
        parser.error(f"No normal evaluation in the summary for: {', '.join(missing)}")
    normal_tools = common_tools(data, arms, None, VARIED_EVAL_TOOLS)
    if len(normal_tools) != len(VARIED_EVAL_TOOLS):
        left = sorted(set(VARIED_EVAL_TOOLS) - set(normal_tools))
        parser.error(f"The normal evaluation is incomplete: tools {left}")
    normal = {a: per_seed(data[a][None], normal_tools, seeds) for a in arms}
    tables = condition_tables(data, arms, OBJECT_PROBE_NAMES, VARIED_EVAL_TOOLS, seeds)

    report: dict = {"seeds": seeds, "success": {}, "differences": {}, "memory": {}}

    def row(name, tools, values):
        report["success"][name] = {a: values[a].tolist() for a in arms} | {"tools": tools}
        cells = "".join(
            f"{100 * values[a].mean():>12.1f} ± {100 * values[a].std(ddof=1):4.1f}" for a in arms
        )
        print(f"{name:<22s}{tools:>6d}{cells}")

    print("Success (%, both path types, mean ± sd over seeds)\n")
    print(f"{'':<22s}{'tools':>6s}" + "".join(f"{a:>19s}" for a in arms))
    row("standard disk", len(normal_tools), normal)
    for probe in OBJECT_PROBE_NAMES:
        row(probe, tables[probe]["tools"], {a: tables[probe][a]["probed"] for a in arms})
    for name, probes in VARIED_PROBE_SETS.items():
        fewest = min(tables[p]["tools"] for p in probes)
        row(f"mean, {name}", fewest, {a: set_mean(tables, a, probes, "probed") for a in arms})

    first, second = VARIED_COMPARISON
    print(f"\n1 and 2. {first} minus {second} (points, 95 % bootstrap over seeds; * excludes zero)")
    values = {"standard disk": (normal[first], normal[second])}
    for name, probes in VARIED_PROBE_SETS.items():
        values[name] = tuple(set_mean(tables, a, probes, "probed") for a in (first, second))
    for probe in OBJECT_PROBE_NAMES:
        values[probe] = (tables[probe][first]["probed"], tables[probe][second]["probed"])
    for name, (a, b) in values.items():
        report["differences"][name] = d = bootstrap_difference(a, b)
        print(f"  {name:<20s}{fmt(d)}")

    with_memory, without = VARIED_MEMORY_PAIR
    print(f"\n3. Change from the standard disk: {with_memory} minus {without}")
    for name, probes in VARIED_PROBE_SETS.items():
        change = {
            a: set_mean(tables, a, probes, "probed") - set_mean(tables, a, probes, "normal")
            for a in VARIED_MEMORY_PAIR
        }
        d = bootstrap_difference(change[with_memory], change[without])
        report["memory"][name] = d | {a: c.tolist() for a, c in change.items()}
        means = ", ".join(f"{a} {100 * c.mean():+.1f}" for a, c in change.items())
        print(f"  {name:<20s}{fmt(d)}   ({means})")

    seen, shapes = report["differences"]["seen kinds"], report["differences"]["new shapes"]
    standard, memory = report["differences"]["standard disk"], report["memory"]["seen kinds"]
    report["read_outs"] = {
        "helps on seen kinds": seen["low"] > 0,
        "carries over to new shapes": shapes["low"] > 0,
        "costs on the standard disk": standard["high"] < 0,
        "memory helps with an unannounced object": memory["low"] > 0,
    }
    print("\nFixed read-outs:")
    for name, answer in report["read_outs"].items():
        print(f"  {name}: {'yes' if answer else 'no'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
