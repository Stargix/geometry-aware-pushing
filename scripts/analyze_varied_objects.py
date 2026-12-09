"""Does training on varied disks help with other objects, and does memory? (protocol v13,
v15 and v16)

Reads a summary JSON of summarize_path_evals.py --out with the evaluations of a study's
arms on the protocol paths, normally (the standard disk) and under v11's object probes.
``--study`` picks the arms, seeds, contrasts and read-outs (protocol.OBJECT_STUDIES):

- v13: varied disks with and without memory, against v10's best policy ("one disk").
- v15: the same with the missing fourth policy (one disk, no memory) and five seeds for
  the two policies of the main comparison.
- v16: varied disks and paths together, against varied disks and against one disk.

Success is averaged per training seed over both path types and the test tools
evaluated under the probe by every arm (a tool whose start would touch a larger
object is left out everywhere), then over the probes of a set: the "seen kinds" (size,
mass and friction, at the ends of the training ranges) and the "new shapes" (square,
rectangle and hexagon, which no policy was trained on).

A contrast adds and subtracts the arms' means of one measure, with a 95 % bootstrap
interval resampling each arm's seeds. The measure is the success, or its change from the
standard disk (v11's measure of whether memory helps with an unannounced object: the
change, not the success, because memory also helps with the tool). The read-outs fixed
before the runs each name a contrast, a condition and the side of zero its interval must
lie on. Everything else is descriptive.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def check_seeds(data: dict, seeds: dict, tools) -> None:
    """Every evaluated test tool needs every seed of its arm: a missing one is an error, not a
    gap. Other tools in the summary (an arm's earlier evaluations on its training tools, with
    fewer seeds) are not used and not checked."""
    for arm, probes in data.items():
        for probe, table in probes.items():
            for tool, values in table.items():
                if tool not in tools:
                    continue
                if missing := sorted(set(seeds[arm]) - set(values)):
                    raise ValueError(f"{arm}, {probe or 'normal'}, tool {tool}: no seeds {missing}")


def common_tools(data: dict, arms, probe: str | None, tools) -> list[int]:
    """The tools every arm was evaluated on, normally and under ``probe``."""
    needed = [data[arm].get(p, {}) for arm in arms for p in (None, probe)]
    return [t for t in tools if all(t in table for table in needed)]


def per_seed(table: dict, tools, seeds) -> np.ndarray:
    """Each seed's mean success over ``tools``."""
    return np.array([np.mean([table[t][s] for t in tools]) for s in seeds])


def condition_tables(data: dict, arms, probes, tools, seeds: dict) -> dict:
    """{probe: {"tools": n, arm: {"normal": per seed, "probed": per seed}}}, same tools per arm."""
    tables = {}
    for probe in probes:
        shared = common_tools(data, arms, probe, tools)
        if not shared:
            raise ValueError(f"No tool was evaluated under {probe} by every arm")
        tables[probe] = {"tools": len(shared)} | {
            arm: {"normal": per_seed(data[arm][None], shared, seeds[arm]),
                  "probed": per_seed(data[arm][probe], shared, seeds[arm])}
            for arm in arms
        }  # fmt: skip
    return tables


def set_mean(tables: dict, arm: str, probes, key: str) -> np.ndarray:
    """Per-seed mean over a set's probes of the arm's "probed" or "normal" success."""
    return np.mean([tables[p][arm][key] for p in probes], axis=0)


def contrast(values: dict, weights: dict, samples=10000, seed=0) -> dict:
    """The weighted sum of the arms' means, resampling each arm's seeds independently.

    With weights 1 and -1 this is summarize_path_evals.bootstrap_difference."""
    rng = np.random.default_rng(seed)
    draws, total = np.zeros(samples), 0.0
    for arm, weight in weights.items():
        v = np.asarray(values[arm], dtype=float)
        draws += weight * rng.choice(v, (samples, len(v))).mean(axis=1)
        total += weight * v.mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(total), "low": float(low), "high": float(high),
            "excludes_zero": bool(low > 0 or high < 0)}  # fmt: skip


def main():
    from effector_geometry.protocol import (
        OBJECT_PROBE_NAMES,
        OBJECT_STUDIES,
        VARIED_EVAL_TOOLS,
        VARIED_PROBE_SETS,
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("summary", type=Path, help="summarize_path_evals.py --out JSON")
    parser.add_argument("--study", choices=OBJECT_STUDIES, default="v13")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from analyze_object_probe import collect, fmt

    study = OBJECT_STUDIES[args.study]
    arms, seeds = list(study["arms"]), study["seeds"]
    summary = json.loads(args.summary.read_text())
    groups = summary["groups"] if "groups" in summary else summary
    data = collect(groups, study["arms"], OBJECT_PROBE_NAMES)
    missing = [a for a in arms if a not in data or None not in data[a]]
    if missing:
        parser.error(f"No normal evaluation in the summary for: {', '.join(missing)}")
    normal_tools = common_tools(data, arms, None, VARIED_EVAL_TOOLS)
    if len(normal_tools) != len(VARIED_EVAL_TOOLS):
        left = sorted(set(VARIED_EVAL_TOOLS) - set(normal_tools))
        parser.error(f"The normal evaluation is incomplete: tools {left}")
    try:
        check_seeds(data, seeds, set(VARIED_EVAL_TOOLS))
    except ValueError as error:
        parser.error(str(error))
    normal = {a: per_seed(data[a][None], normal_tools, seeds[a]) for a in arms}
    tables = condition_tables(data, arms, OBJECT_PROBE_NAMES, VARIED_EVAL_TOOLS, seeds)

    # Per-seed values of both measures in every condition.
    success = {"standard disk": normal}
    change = {}
    for name, probes in VARIED_PROBE_SETS.items():
        success[name] = {a: set_mean(tables, a, probes, "probed") for a in arms}
        change[name] = {a: success[name][a] - set_mean(tables, a, probes, "normal") for a in arms}
    for probe in OBJECT_PROBE_NAMES:
        success[probe] = {a: tables[probe][a]["probed"] for a in arms}
        change[probe] = {a: success[probe][a] - tables[probe][a]["normal"] for a in arms}
    measures = {"success": success, "change": change}
    tools = {"standard disk": len(normal_tools)} | {p: tables[p]["tools"] for p in tables}
    tools |= {n: min(tables[p]["tools"] for p in probes) for n, probes in VARIED_PROBE_SETS.items()}

    report: dict = {"study": args.study, "seeds": {a: list(seeds[a]) for a in arms}}
    report["success"] = {
        name: {a: v.tolist() for a, v in values.items()} | {"tools": tools[name]}
        for name, values in success.items()
    }
    width = max(21, *(len(a) + 2 for a in arms))
    print("Success (%, both path types, mean ± sd over seeds)\n")
    print(f"{'':<22s}{'tools':>6s}" + "".join(f"{a:>{width}s}" for a in arms))
    print(f"{'seeds':<28s}" + "".join(f"{len(seeds[a]):>{width}d}" for a in arms))
    for name, values in success.items():
        cells = (f"{100 * values[a].mean():.1f} ± {100 * values[a].std(ddof=1):4.1f}" for a in arms)
        print(f"{name:<22s}{tools[name]:>6d}" + "".join(f"{c:>{width}s}" for c in cells))

    report["contrasts"] = {}
    for label, (measure, weights) in study["contrasts"].items():
        terms = " ".join(f"{'+' if w > 0 else '-'} [{a}]" for a, w in weights.items())
        what = "success" if measure == "success" else "change from the standard disk"
        print(f"\n{label}: {terms}\n  ({what}, points, 95 % bootstrap over seeds; * excludes zero)")
        results = {name: contrast(v, weights) for name, v in measures[measure].items()}
        report["contrasts"][label] = {"measure": measure, "weights": weights, "results": results}
        for name, d in results.items():
            print(f"  {name:<20s}{fmt(d)}")

    report["read_outs"] = {}
    print("\nFixed read-outs:")
    for name, (label, condition, side) in study["read_outs"].items():
        d = report["contrasts"][label]["results"][condition]
        answer = d["low"] > 0 if side == "above" else d["high"] < 0
        report["read_outs"][name] = answer
        print(f"  {name}: {'yes' if answer else 'no'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
