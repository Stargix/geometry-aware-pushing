"""Summarize path-tracking evaluations over training seeds.

Reads the results.json files written by evaluate_path.py, keeps those for one
scenario file, and groups them by training setting: the run name without its
date and seed, plus the checkpoint file, any non-default evaluation action
limit (--clip-actions) and, for multi-tool checkpoints (evaluated with
--mesh-parts), the evaluation tool. For each group and path type it
reports success as the mean and standard deviation over seeds, the range, and
the per-seed values, together with the median cross-track error and the
completion. Single episodes are not repeatable on the GPU, so compare groups by
these seed statistics, not by individual seeds or cases.

For multi-tool checkpoints, the protocol's tool sets (``effector_geometry.protocol``:
held-out, unseen-family and training tools, and protocol v4's confirmation sets)
are also aggregated: per seed, success is averaged over the set's tools
(straight, curve, and both path types together), then reported as mean and
standard deviation over seeds. Success on the held-out tools, both path types,
is the protocol's primary metric. A set is complete when every tool in it was
evaluated for that seed; partial sets are labelled. Evaluations under a
diagnostic probe (evaluate_path.py --probe) form their own groups ("probe-<name>");
compare one with the same checkpoints' normal evaluation using --compare --paired.

A seed whose mean completion over both path types is below --stalled is listed
as stalled (the policy never learned to push); it is still included in the
statistics. When a seed was evaluated more than once on the same scenario
file, the latest evaluation is used. Folders without results.json (evaluations
still running, e.g. in a parallel job) are skipped with a message.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from effector_geometry.protocol import CONFIRMATION_TOOL_SETS, TOOL_SETS

FAMILIES = ("straight", "curve")
ALL_TOOL_SETS = {**TOOL_SETS, **CONFIRMATION_TOOL_SETS}
TOOL_GROUP = re.compile(r"^(?P<base>.+) on tool(?P<tool>\d+)$")
# Optional "YYYY-MM-DD_hh-mm-ss_" prefix added by the runner, then the setting and seed.
RUN_NAME = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_)?(?P<setting>.+)_seed(?P<seed>\d+)$"
)


def clip_tag(report):
    """Evaluations with a different action limit are a separate group."""
    clip = report.get("clip_actions", 1.0)
    return "" if clip == 1.0 else f" clip{clip:g}"


def probe_tag(report):
    """Evaluations under a diagnostic probe are a separate group."""
    return f" probe-{report['probe']}" if report.get("probe") else ""


def tool_tag(report):
    """Multi-tool checkpoints are evaluated tool by tool; each tool is its own group."""
    return f" on tool{report['tool_seed']}" if report.get("mesh_parts") else ""


def load(results_files, scenarios=None):
    """Load evaluations, optionally only those run on a given scenario file."""
    evaluations = []
    for path in results_files:
        if not Path(path).is_file():
            # An evaluation still running (e.g. in a parallel job) has its folder but
            # no results.json yet; leave it out rather than fail the whole summary.
            print(f"Skipping unfinished evaluation (no results.json): {Path(path).parent}")
            continue
        report = json.loads(Path(path).read_text())
        if scenarios and Path(report["scenarios"]).name != Path(scenarios).name:
            continue
        if not report.get("checkpoint"):
            continue
        checkpoint = Path(report["checkpoint"])
        match = RUN_NAME.match(checkpoint.parent.name)
        if not match:
            raise ValueError(f"Unrecognised run name: {checkpoint.parent.name}")
        evaluations.append(
            {
                "group": f"{match['setting']} {checkpoint.stem}{clip_tag(report)}"
                f"{probe_tag(report)}{tool_tag(report)}",
                "seed": int(match["seed"]),
                "scenarios": Path(report["scenarios"]).name,
                "families": report["families"],
                "file": str(path),
            }
        )
    return evaluations


def summarize(evaluations, stalled=0.2):
    groups = {}
    for evaluation in evaluations:
        groups.setdefault(evaluation["group"], []).append(evaluation)
    summary = {}
    for group, members in sorted(groups.items()):
        # Keep the latest evaluation per seed; folder names end in a timestamp.
        latest = {}
        for member in sorted(members, key=lambda e: Path(e["file"]).parent.name[-15:]):
            latest[member["seed"]] = member
        members = [latest[seed] for seed in sorted(latest)]
        seeds = [m["seed"] for m in members]
        if len({m["scenarios"] for m in members}) != 1:
            raise ValueError(f"{group}: evaluations use different scenario files")
        entry = {
            "seeds": seeds,
            "scenarios": members[0]["scenarios"],
            "replaced_evaluations": len(groups[group]) - len(members),
        }
        completion = np.zeros(len(members))
        for family in FAMILIES:
            data = [m["families"][family] for m in members]
            success = np.array([np.mean(d["success"]) for d in data])
            cross = np.array([np.median(d["max_cross_track_m"]) for d in data])
            done = np.array([np.mean(d["completion"]) for d in data])
            completion += done / len(FAMILIES)
            entry[family] = {
                "cases": len(data[0]["success"]),
                "success_mean": float(success.mean()),
                "success_std": float(success.std(ddof=1)) if len(success) > 1 else 0.0,
                "success_min": float(success.min()),
                "success_max": float(success.max()),
                "success_per_seed": success.tolist(),
                "median_cross_track_m": float(np.mean(cross)),
                "completion_mean": float(done.mean()),
            }
        entry["stalled_seeds"] = [s for s, c in zip(seeds, completion) if c < stalled]
        summary[group] = entry
    return summary


def spread(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "per_seed": values.tolist(),
    }


def aggregate_tool_sets(summary, tool_sets=ALL_TOOL_SETS):
    """Average success over each tool set per seed, for groups evaluated tool by tool."""
    by_base = {}
    for group, entry in summary.items():
        match = TOOL_GROUP.match(group)
        if match:
            by_base.setdefault(match["base"], {})[int(match["tool"])] = entry
    aggregates = {}
    for base, tools in sorted(by_base.items()):
        for name, members in tool_sets.items():
            present = [t for t in members if t in tools]
            if not present:
                continue
            # Seeds evaluated on every present tool of the set.
            seeds = sorted(set.intersection(*(set(tools[t]["seeds"]) for t in present)))
            if not seeds:
                continue
            per_family, per_tool = {}, {}
            for family in FAMILIES:
                rows = []
                for t in present:
                    entry = tools[t]
                    lookup = dict(zip(entry["seeds"], entry[family]["success_per_seed"]))
                    rows.append([lookup[s] for s in seeds])
                per_family[family] = np.mean(rows, axis=0)
                per_tool[family] = np.array(rows)
            label = f"{base} on {name}"
            if len(present) < len(members):
                label += f" ({len(present)} of {len(members)})"
            aggregates[label] = {
                "tools": present,
                "complete": len(present) == len(members),
                "seeds": seeds,
                **{family: spread(per_family[family]) for family in FAMILIES},
                "both": spread(np.mean([per_family[f] for f in FAMILIES], axis=0)),
                # Success per tool (rows, in "tools" order) and seed (columns), both
                # path types: what the tool-and-seed bootstrap resamples.
                "both_per_tool": np.mean([per_tool[f] for f in FAMILIES], axis=0).tolist(),
            }
    return aggregates


def bootstrap_difference(first, second, samples=10000, seed=0):
    """Mean of ``first`` minus mean of ``second`` with a 95 % bootstrap interval.

    Each policy's per-seed values are resampled independently (the seeds of two
    policies are not paired), as the evaluation protocol specifies.
    """
    rng = np.random.default_rng(seed)
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    draws = rng.choice(first, (samples, len(first))).mean(axis=1) - rng.choice(
        second, (samples, len(second))
    ).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "difference": float(first.mean() - second.mean()),
        "low": float(low),
        "high": float(high),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def bootstrap_paired_difference(first, second, samples=10000, seed=0):
    """Mean of ``first`` minus ``second`` for the same seeds, with a 95 % bootstrap interval.

    For a probe against the same checkpoints' normal evaluation: the values are
    paired by training seed, so the per-seed differences are resampled.
    """
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape:
        raise ValueError("Paired values need the same seeds")
    differences = first - second
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, (samples, len(differences))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "difference": float(differences.mean()),
        "low": float(low),
        "high": float(high),
        "excludes_zero": bool(low > 0 or high < 0),
    }


PROBE_LABEL = re.compile(r"^(?P<base>.+) probe-(?P<probe>\S+) on (?P<set>.+)$")
PARTIAL = re.compile(r" \(\d+ of \d+\)$")


def probe_differences(aggregates):
    """Every probe's tool-set label against the same checkpoints' normal evaluation.

    ``{probe label: {"normal": label, "tools": [...], "seeds": [...], **paired
    bootstrap}}`` for each probe label whose unprobed label (the same text without
    " probe-<name>") exists. A probe that covers only some of a set's tools (a region
    a tool does not have) is compared with the normal evaluation on those same tools.
    """
    out = {}
    for label, entry in aggregates.items():
        match = PROBE_LABEL.match(label)
        if not match or not isinstance(entry, dict) or "seeds" not in entry:
            continue
        normal = f"{match['base']} on {match['set']}"
        if normal not in aggregates:
            # The normal label of the same set, complete or partial.
            stem = f"{match['base']} on {PARTIAL.sub('', match['set'])}"
            candidates = [k for k in aggregates if k == stem or PARTIAL.sub("", k) == stem]
            if not candidates:
                continue
            normal = candidates[0]
        reference = aggregates[normal]
        tools = entry["tools"]
        if not set(tools) <= set(reference["tools"]):
            continue
        seeds = sorted(set(entry["seeds"]) & set(reference["seeds"]))
        if not seeds:
            continue
        # The normal evaluation's success on the probe's tools, per seed.
        rows = [reference["both_per_tool"][reference["tools"].index(t)] for t in tools]
        normal_per_seed = dict(zip(reference["seeds"], np.mean(rows, axis=0)))
        first = [dict(zip(entry["seeds"], entry["both"]["per_seed"]))[s] for s in seeds]
        second = [float(normal_per_seed[s]) for s in seeds]
        out[label] = {"normal": normal, "tools": tools, "seeds": seeds,
                      **bootstrap_paired_difference(first, second)}  # fmt: skip
    return out


def bootstrap_difference_tools(first, second, samples=10000, seed=0):
    """As ``bootstrap_difference``, but also resampling the tools.

    ``first`` and ``second`` are (tools x seeds) success tables on the same tools in
    the same order. Each draw resamples each policy's seeds independently and one
    set of tools for both (the tools are shared, so the comparison stays paired by
    tool). This adds the uncertainty from which tools happened to be held out,
    which the planned comparison (seeds only) leaves out; it is a sensitivity
    check, not a replacement for the planned comparison.
    """
    rng = np.random.default_rng(seed)
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape[0] != second.shape[0]:
        raise ValueError("Both tables need the same tools")
    tools = first.shape[0]
    draws = np.empty(samples)
    for i in range(samples):
        t = rng.integers(0, tools, tools)
        a = first[t][:, rng.integers(0, first.shape[1], first.shape[1])]
        b = second[t][:, rng.integers(0, second.shape[1], second.shape[1])]
        draws[i] = a.mean() - b.mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "difference": float(first.mean() - second.mean()),
        "low": float(low),
        "high": float(high),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def print_aggregates(aggregates):
    if not aggregates:
        return
    print("tool set | seeds | tools | straight | curve | both path types (mean +/- sd over seeds)")
    for label, entry in aggregates.items():
        cells = " | ".join(
            f"{entry[k]['mean'] * 100:.1f} +/- {entry[k]['std'] * 100:.1f} %"
            for k in (*FAMILIES, "both")
        )
        print(f"{label} | {len(entry['seeds'])} | {len(entry['tools'])} | {cells}")


def print_table(summary):
    print(
        "group | seeds | path type | success mean +/- sd [min-max] | per seed | "
        "median cross-track | completion"
    )
    for group, entry in summary.items():
        for family in FAMILIES:
            f = entry[family]
            per_seed = " ".join(f"{v * 100:.0f}" for v in f["success_per_seed"])
            print(
                f"{group} | {len(entry['seeds'])} | {family} ({f['cases']}) | "
                f"{f['success_mean'] * 100:.1f} +/- {f['success_std'] * 100:.1f} % "
                f"[{f['success_min'] * 100:.0f}-{f['success_max'] * 100:.0f}] | {per_seed} | "
                f"{f['median_cross_track_m'] * 100:.2f} cm | {f['completion_mean'] * 100:.0f} %"
            )
        if entry["replaced_evaluations"]:
            print(f"{group}: {entry['replaced_evaluations']} earlier evaluation(s) replaced")
        if entry["stalled_seeds"]:
            print(f"{group}: stalled seeds {entry['stalled_seeds']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "results", nargs="+", type=Path, help="results.json files or evaluation folders"
    )
    parser.add_argument("--scenarios", type=Path, help="Only evaluations on this scenario file")
    parser.add_argument("--stalled", type=float, default=0.2, help="Completion threshold")
    parser.add_argument("--out", type=Path, help="Also write the summary as JSON")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Two tool-set labels as printed (e.g. the geometry-aware and -blind settings "
        "'on held-out tools'); prints FIRST minus SECOND for both path types together, "
        "with a 95 %% bootstrap interval over seeds",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="With --compare: the two labels are the same checkpoints (e.g. a probe and the "
        "normal evaluation), so compare seed by seed on their common seeds",
    )
    parser.add_argument(
        "--probe-differences",
        action="store_true",
        help="Print every probe's tool-set result minus the same checkpoints' normal "
        "evaluation, paired by seed, with a 95 %% bootstrap interval",
    )
    args = parser.parse_args()
    if args.paired and not args.compare:
        parser.error("--paired needs --compare")
    files = [p / "results.json" if p.is_dir() else p for p in args.results]
    evaluations = load(files, args.scenarios)
    if not evaluations:
        parser.error("No checkpoint evaluations found for these inputs")
    summary = summarize(evaluations, args.stalled)
    print_table(summary)
    aggregates = aggregate_tool_sets(summary)
    print_aggregates(aggregates)
    if args.compare:
        missing = [label for label in args.compare if label not in aggregates]
        if missing:
            parser.error(f"Unknown tool-set labels: {missing}")
        a, b = (aggregates[label] for label in args.compare)
        if args.paired:
            seeds = sorted(set(a["seeds"]) & set(b["seeds"]))
            if not seeds:
                parser.error("--paired: the two labels share no seeds")
            first, second = (
                [dict(zip(x["seeds"], x["both"]["per_seed"]))[s] for s in seeds] for x in (a, b)
            )
            result = bootstrap_paired_difference(first, second)
        else:
            first, second = a["both"]["per_seed"], b["both"]["per_seed"]
            result = bootstrap_difference(first, second)
        verdict = "excludes zero" if result["excludes_zero"] else "includes zero"
        pairing = f", paired over {len(first)} seeds" if args.paired else ""
        print(
            f"{args.compare[0]} minus {args.compare[1]}: "
            f"{result['difference'] * 100:+.1f} points, 95 % interval "
            f"[{result['low'] * 100:+.1f}, {result['high'] * 100:+.1f}] ({verdict}{pairing})"
        )
        comparison = {
            "first": args.compare[0],
            "second": args.compare[1],
            "paired": args.paired,
            **result,
        }
        if not args.paired and a["tools"] == b["tools"] and len(a["tools"]) > 1:
            tools = bootstrap_difference_tools(a["both_per_tool"], b["both_per_tool"])
            verdict = "excludes zero" if tools["excludes_zero"] else "includes zero"
            print(
                f"  sensitivity, resampling seeds and the {len(a['tools'])} tools: 95 % "
                f"interval [{tools['low'] * 100:+.1f}, {tools['high'] * 100:+.1f}] ({verdict})"
            )
            comparison["seeds_and_tools"] = tools
        aggregates["comparison"] = comparison
    if args.probe_differences:
        differences = probe_differences(aggregates)
        print("\nProbes minus the same checkpoints' normal evaluation (both path types, paired"
              " by seed, 95 % bootstrap interval):")  # fmt: skip
        for label, result in differences.items():
            print(
                f"  {label}: {result['difference'] * 100:+.1f} points "
                f"[{result['low'] * 100:+.1f}, {result['high'] * 100:+.1f}] "
                f"({len(result['seeds'])} seeds)"
            )
        aggregates["probe_differences"] = differences
    if args.out:
        if args.out.exists():
            parser.error(f"Refusing to overwrite: {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"groups": summary, "tool_sets": aggregates} if aggregates else summary
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Summary written to {args.out}")


if __name__ == "__main__":
    main()
