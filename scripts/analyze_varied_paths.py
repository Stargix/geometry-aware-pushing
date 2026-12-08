"""Does training on varied paths help with other kinds of path? (protocol v16)

Reads evaluation folders of evaluate_path.py: the arms of ``VARIED_PATH_ARMS`` on the
protocol paths and on v14's new kinds (make_path_scenarios.py --new-paths), for
``VARIED_PATH_SEEDS`` and ``VARIED_PATH_EVAL_TOOLS``. "one path family" is v10's best
policy with its existing evaluations (v10, v14). Folders of other policies and probes are
ignored. A missing evaluation is an error, not a gap.

Success is averaged over the kinds of a set (``VARIED_PATH_SETS``): the protocol paths, the
kinds inside the varied training ranges, and the S-curves, which no policy trained on. Each
difference between two arms has a 95 % bootstrap interval that resamples each arm's seeds
independently and the tools, the same for both arms.

Read-outs fixed before the runs (``VARIED_PATH_READ_OUTS``): each names a comparison, a set
and the side of zero the interval must lie on. v14's rule is also applied to every arm: a
kind is still a weakness if the arm loses at least ``NEW_PATH_WEAKNESS`` on it against the
kind it was made from, with the interval below zero. Everything else is descriptive.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("evals", type=Path, nargs="+", help="Evaluation folders (outputs/eval/*/)")
    parser.add_argument("--normal", default="path_eval_seed2002_n128.json",
                        help="File name of the protocol scenarios")  # fmt: skip
    parser.add_argument("--new", default="new_paths_seed2002_n128.json",
                        help="File name of the new paths' scenarios")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from analyze_new_paths import paired_change, tables
    from analyze_object_probe import fmt
    from summarize_path_evals import bootstrap_difference_tools, load, spread

    from effector_geometry.paths import FAMILIES, NEW_PATHS
    from effector_geometry.protocol import (
        NEW_PATH_WEAKNESS,
        VARIED_PATH_ARMS,
        VARIED_PATH_COMPARISONS,
        VARIED_PATH_EVAL_TOOLS,
        VARIED_PATH_READ_OUTS,
        VARIED_PATH_SEEDS,
        VARIED_PATH_SETS,
    )

    success: dict = {}  # {arm: {kind: tools x seeds}}
    reasons: dict = {}
    for arm, setting in VARIED_PATH_ARMS.items():
        # outputs/eval holds thousands of folders: read only this policy's.
        files = [d / "results.json" for d in args.evals if f"_{setting}_" in d.name]
        result = {}
        for scenarios, kinds in ((args.normal, FAMILIES), (args.new, tuple(NEW_PATHS))):
            try:
                result |= tables(load(files, scenarios), setting, kinds,
                                 VARIED_PATH_EVAL_TOOLS, VARIED_PATH_SEEDS)  # fmt: skip
            except ValueError as error:
                parser.error(f"{arm}, {scenarios}: {error}")
        success[arm] = {kind: table["success"] for kind, table in result.items()}
        reasons[arm] = {kind: table["reasons"] for kind, table in result.items()}
        for name, members in VARIED_PATH_SETS.items():
            success[arm][name] = np.mean([success[arm][k] for k in members], axis=0)

    arms = list(VARIED_PATH_ARMS)
    conditions = list(success[arms[0]])  # the kinds, then the sets
    report: dict = {"seeds": list(VARIED_PATH_SEEDS), "tools": len(VARIED_PATH_EVAL_TOOLS)}
    report["success"] = {
        arm: {name: spread(table.mean(axis=0)) for name, table in values.items()}
        for arm, values in success.items()
    }
    report["reasons"] = reasons
    width = max(len(a) for a in arms) + 2
    print(f"Success (%, {len(VARIED_PATH_EVAL_TOOLS)} tools, mean ± sd over seeds "
          f"{list(VARIED_PATH_SEEDS)})\n")  # fmt: skip
    print(f"{'':<16s}" + "".join(f"{a:>{width}s}" for a in arms))
    for name in conditions:
        cells = (report["success"][a][name] for a in arms)
        cells = (f"{100 * c['mean']:.1f} ± {100 * c['std']:4.1f}" for c in cells)
        print(f"{name:<16s}" + "".join(f"{c:>{width}s}" for c in cells))

    report["differences"] = {}
    for label, (first, second) in VARIED_PATH_COMPARISONS.items():
        print(f"\n{label}: {first} minus {second} (points, 95 % bootstrap over seeds and tools; "
              "* excludes zero)")  # fmt: skip
        results = {
            name: bootstrap_difference_tools(success[first][name], success[second][name])
            for name in conditions
        }
        report["differences"][label] = results
        for name, d in results.items():
            print(f"  {name:<16s}{fmt(d)}")

    print(f"\nWeaknesses by v14's rule (at least {100 * NEW_PATH_WEAKNESS:.0f} points below the "
          "kind it was made from, interval below zero):")  # fmt: skip
    report["weaknesses"] = {}
    for arm in arms:
        weak = {}
        for kind, spec in NEW_PATHS.items():
            d = paired_change(success[arm][kind], success[arm][spec.compare_with])
            if d["difference"] <= -NEW_PATH_WEAKNESS and d["high"] < 0:
                weak[kind] = d
        report["weaknesses"][arm] = weak
        print(
            f"  {arm}: " + (", ".join(f"{k} {fmt(d).strip()}" for k, d in weak.items()) or "none")
        )

    report["read_outs"] = {}
    print("\nFixed read-outs:")
    for name, (label, condition, side) in VARIED_PATH_READ_OUTS.items():
        d = report["differences"][label][condition]
        answer = d["low"] > 0 if side == "above" else d["high"] < 0
        report["read_outs"][name] = answer
        print(f"  {name}: {'yes' if answer else 'no'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
