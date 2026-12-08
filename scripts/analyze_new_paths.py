"""How well does the best policy follow other kinds of path? (protocol v14)

Reads evaluation folders of evaluate_path.py: ``NEW_PATH_ARM`` on the new paths
(make_path_scenarios.py --new-paths) and its existing normal evaluations on the
protocol paths, for ``NEW_PATH_SEEDS`` and ``NEW_PATH_EVAL_TOOLS``. Folders of other
policies, probes and scenario files are ignored. A missing evaluation is an error, not
a gap.

Every new path is a protocol path with one thing changed (``paths.NEW_PATHS``), so each
kind is compared with the kind it was made from: same start positions, same tools, same
checkpoints. The difference in success has a 95 % bootstrap interval that resamples the
training seeds and the tools, each the same for both kinds.

Read-out fixed before the runs: a kind of path is a weakness if the policy loses at
least ``NEW_PATH_WEAKNESS`` on it and the interval lies below zero. Training on varied
paths is worth its own protocol version if there is at least one weakness. Everything
else is descriptive, including why the failed episodes failed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# PathTracker.failure_reason, by its first words.
REASONS = {"cross-track": "off the path", "checkpoints": "not finished",
           "no stable finish": "no stable finish"}  # fmt: skip


def tables(evaluations: list[dict], setting: str, kinds, tools, seeds) -> dict:
    """{kind: {"success": tools x seeds, "reasons": {reason: share of all episodes}}}."""
    from analyze_object_probe import GROUP, arm_of

    latest: dict = {}
    for e in sorted(evaluations, key=lambda e: Path(e["file"]).parent.name[-15:]):
        m = GROUP.match(e["group"])
        if m and not m["probe"] and arm_of(m["setting"], {"arm": setting}):
            latest[int(m["tool"]), e["seed"]] = e["families"]
    missing = [(t, s) for t in tools for s in seeds if (t, s) not in latest]
    if missing:
        raise ValueError(f"{len(missing)} evaluations missing (tool, seed), e.g. {missing[:3]}")
    out = {}
    for kind in kinds:
        cells = [[latest[t, s][kind] for s in seeds] for t in tools]
        reasons = [r for row in cells for cell in row for r in cell["reasons"]]
        out[kind] = {
            "success": np.array([[np.mean(cell["success"]) for cell in row] for row in cells]),
            "reasons": {
                name: float(np.mean([r.startswith(start) for r in reasons]))
                for start, name in REASONS.items()
            },
        }
    return out


def paired_change(new: np.ndarray, reference: np.ndarray, samples=10000, seed=0) -> dict:
    """Mean of ``new`` minus ``reference`` (tools x seeds tables of the same tools and
    checkpoints), resampling tools and seeds."""
    rng = np.random.default_rng(seed)
    change = new - reference
    tools, seeds = change.shape
    draws = [
        change[rng.integers(0, tools, tools)][:, rng.integers(0, seeds, seeds)].mean()
        for _ in range(samples)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(change.mean()), "low": float(low), "high": float(high),
            "excludes_zero": bool(low > 0 or high < 0)}  # fmt: skip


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

    from analyze_object_probe import fmt
    from summarize_path_evals import load, spread

    from effector_geometry.paths import FAMILIES, NEW_PATHS
    from effector_geometry.protocol import (
        NEW_PATH_ARM,
        NEW_PATH_EVAL_TOOLS,
        NEW_PATH_SEEDS,
        NEW_PATH_WEAKNESS,
    )

    # outputs/eval holds thousands of folders: read only this policy's.
    files = [d / "results.json" for d in args.evals if f"_{NEW_PATH_ARM}_" in d.name]
    wanted = (NEW_PATH_ARM, NEW_PATH_EVAL_TOOLS, NEW_PATH_SEEDS)
    result = {}
    for scenarios, kinds in ((args.normal, FAMILIES), (args.new, tuple(NEW_PATHS))):
        setting, tools, seeds = wanted
        try:
            result |= tables(load(files, scenarios), setting, kinds, tools, seeds)
        except ValueError as error:
            parser.error(f"{scenarios}: {error}")

    report: dict = {"arm": NEW_PATH_ARM, "seeds": list(NEW_PATH_SEEDS), "kinds": {}}
    print(f"{len(NEW_PATH_EVAL_TOOLS)} tools, seeds {list(NEW_PATH_SEEDS)}; success in %, mean +/- "
          "sd over seeds;\nchange in points with a 95 % bootstrap over tools and seeds "
          "(* excludes zero)\n")  # fmt: skip
    print(
        f"{'kind':<15s}{'success':>14s}   {'made from':<15s}{'change':<26s}why it failed (% of all)"
    )
    for kind, table in result.items():
        success = spread(table["success"].mean(axis=0))
        entry = {"success": success, "per_tool": table["success"].mean(axis=1).tolist(),
                 "reasons": table["reasons"]}  # fmt: skip
        change = ""
        reference = NEW_PATHS[kind].compare_with if kind in NEW_PATHS else ""
        if reference:
            d = paired_change(table["success"], result[reference]["success"])
            weak = d["difference"] <= -NEW_PATH_WEAKNESS and d["high"] < 0
            entry |= {"reference": reference, "change": d, "weakness": weak}
            change = fmt(d)
        report["kinds"][kind] = entry
        why = ", ".join(f"{name} {100 * share:.0f}" for name, share in table["reasons"].items())
        print(f"{kind:<15s}{100 * success['mean']:>7.1f} +/-{100 * success['std']:4.1f}   "
              f"{reference:<15s}{change:<26s}{why}")  # fmt: skip

    weak = [kind for kind, entry in report["kinds"].items() if entry.get("weakness")]
    report["weaknesses"] = weak
    print(f"\nFixed read-out: a weakness is a loss of at least {100 * NEW_PATH_WEAKNESS:.0f} points "
          "with an interval below zero.")  # fmt: skip
    print(f"Weaknesses: {', '.join(weak) if weak else 'none'}")
    print(f"Training on varied paths is worth its own version: {'yes' if weak else 'no'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
