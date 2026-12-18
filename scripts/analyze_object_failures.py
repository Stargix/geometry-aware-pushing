"""Compare paired object evaluations recorded with evaluate_path --object-diagnostics.

Both evaluations must use the same checkpoint, tool and scenario file. The output
describes contact and motion; it does not infer why contact was lost. Contact is
sampled over physics substeps and success follows evaluate_path's latched rule.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np


def read(folder: Path):
    report = json.loads((folder / "results.json").read_text())
    data = {}
    for family, results in report["families"].items():
        with np.load(folder / f"{family}_traces.npz") as archive:
            required = {"trace", "path", "contact", "object_quat_w", "success_step"}
            if not required.issubset(archive.files):
                raise ValueError(f"{folder}: rerun with --object-diagnostics")
            data[family] = {key: archive[key] for key in required}
        data[family]["success"] = np.asarray(results["success"], dtype=bool)
        data[family]["reasons"] = results["reasons"]
    return report, data


def metrics(data):
    contact = data["contact"].astype(bool)
    positions = data["trace"]
    success = data["success"]
    if contact.shape != positions.shape[:2] or len(success) != contact.shape[1]:
        raise ValueError("Contact, position and success dimensions do not match")
    success_step = data["success_step"]
    if success_step.shape != success.shape or np.any(success != (success_step >= 0)):
        raise ValueError("Success timestamps do not match the evaluation outcome")
    last_step = np.where(success, success_step, len(contact) - 1)
    active = np.arange(len(contact))[:, None] <= last_step[None, :]
    contact = contact & active
    touched = contact.any(axis=0)
    first = np.argmax(contact, axis=0)
    displacement = np.linalg.norm(positions - positions[:1], axis=-1)
    moved = np.where(active, displacement, 0).max(axis=0) >= 0.005
    # Quaternion sign is ambiguous; the absolute dot product gives the rotation
    # angle from the first saved pose without assuming an upright object.
    quaternion = data["object_quat_w"]
    if quaternion.shape != (*contact.shape, 4):
        raise ValueError("Object orientation dimensions do not match contact")
    dots = np.abs(np.sum(quaternion * quaternion[:1], axis=-1))
    rotation = np.where(active, 2 * np.arccos(np.clip(dots, 0, 1)), 0)
    first_seconds = np.where(touched, (first + 1) * 0.02, np.nan)
    contact_duration = contact.sum(axis=0) * 0.02
    return {
        "success": float(success.mean()),
        "contact": float(touched.mean()),
        "moved_5mm": float(moved.mean()),
        "contact_then_failure": float((touched & ~success).mean()),
        "no_contact": float((~touched).mean()),
        "mean_first_contact_s": float(np.nanmean(first_seconds)) if touched.any() else None,
        "mean_contact_duration_s": float(contact_duration.mean()),
        "mean_contact_breaks": float(
            (contact[:-1] & ~contact[1:] & active[1:]).sum(axis=0).mean()
        ),
        "mean_max_rotation_deg": float(np.degrees(rotation.max(axis=0)).mean()),
        "failure_off_path": sum(r.startswith("cross-track") for r in data["reasons"]) / len(success),
        "failure_checkpoints": sum(r.startswith("checkpoints") for r in data["reasons"]) / len(success),
        "failure_finish": data["reasons"].count("no stable finish") / len(success),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True, help="Evaluation folders or globs")
    parser.add_argument("--probe", nargs="+", required=True, help="Object probe folders or globs")
    parser.add_argument("--out", type=Path, help="Write the summary as JSON; refuses overwrite")
    parser.add_argument("--allow-unpaired", action="store_true",
                        help="Report and exclude tools absent from either condition")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error(f"Refusing to overwrite {args.out}")

    def evaluations(patterns, expected_probe):
        folders = sorted({Path(item) for pattern in patterns for item in glob.glob(pattern)})
        if not folders:
            parser.error(f"No evaluation folders found: {patterns}")
        evaluations = {}
        for folder in folders:
            report, data = read(folder)
            probe = report.get("probe")
            if (probe is None) != (expected_probe is None):
                parser.error(f"Unexpected probe {probe!r} in {folder}")
            if expected_probe is not None and probe != expected_probe:
                parser.error(f"Expected probe {expected_probe!r} in {folder}, got {probe!r}")
            if not report.get("checkpoint"):
                parser.error(f"{folder} has no trained checkpoint")
            key = tuple(report.get(k) for k in ("checkpoint", "tool_seed", "design", "scenarios",
                                                  "policy", "seed", "clip_actions", "mesh_parts"))
            if key in evaluations:
                parser.error(f"Duplicate evaluation for {key}; select one folder per run")
            evaluations[key] = (folder, data)
        return evaluations

    probe_folders = sorted({Path(item) for pattern in args.probe for item in glob.glob(pattern)})
    if not probe_folders:
        parser.error("No probe evaluation folders found")
    probe_name = json.loads((probe_folders[0] / "results.json").read_text()).get("probe")
    if not probe_name or not probe_name.startswith("object_"):
        parser.error("The probe must be an object probe")
    baseline = evaluations(args.baseline, None)
    probe = evaluations(args.probe, probe_name)
    baseline_only = baseline.keys() - probe.keys()
    probe_only = probe.keys() - baseline.keys()
    if (baseline_only or probe_only) and not args.allow_unpaired:
        parser.error(f"Unpaired evaluations: {len(baseline.keys() - probe.keys())} baseline, "
                     f"{len(probe.keys() - baseline.keys())} probe")
    common = baseline.keys() & probe.keys()
    if not common:
        parser.error("No matched evaluations")
    rows = []
    for key in sorted(common, key=str):
        baseline_folder, baseline_data = baseline[key]
        probe_folder, probe_data = probe[key]
        if set(baseline_data) != set(probe_data):
            parser.error(f"Evaluation path families differ for {key}")
        for family in baseline_data:
            if not np.array_equal(baseline_data[family]["path"], probe_data[family]["path"]):
                parser.error(f"Paths differ for {key}, {family}")
            before = baseline_data[family]["success"]
            after = probe_data[family]["success"]
            rows.append({"checkpoint": key[0], "tool": key[1], "family": family,
                         "baseline_folder": str(baseline_folder), "probe_folder": str(probe_folder),
                         "episodes": len(before),
                         "success_to_failure": float(np.mean(before & ~after)),
                         "failure_to_success": float(np.mean(~before & after)),
                         "baseline": metrics(baseline_data[family]),
                         "probe": metrics(probe_data[family])})
    # Weight tools equally within a checkpoint, then checkpoints equally. Each
    # checkpoint is a training run; no episode-level pseudo-replication.
    runs = []
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        members = [r for r in rows if r["checkpoint"] == checkpoint]
        match = re.search(r"_seed(\d+)$", Path(checkpoint).parent.name)
        run = {"checkpoint": checkpoint, "training_seed": int(match[1]) if match else None,
               "tools": sorted({r["tool"] for r in members}), "conditions": {}}
        for condition in ("baseline", "probe"):
            values = {}
            for name in members[0][condition]:
                available = [r[condition][name] for r in members if r[condition][name] is not None]
                values[name] = float(np.mean(available)) if available else None
            run["conditions"][condition] = values
        run["delta"] = {
            name: (run["conditions"]["probe"][name] - value
                   if value is not None and run["conditions"]["probe"][name] is not None else None)
            for name, value in run["conditions"]["baseline"].items()
        }
        runs.append(run)
    aggregate = {}
    if all(run["tools"] == runs[0]["tools"] for run in runs):
        for name in runs[0]["delta"]:
            values = [run["delta"][name] for run in runs if run["delta"][name] is not None]
            if len(values) == len(runs):
                aggregate[name] = {"mean": float(np.mean(values)),
                                   "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    summary = {"probe": probe_name, "pairs": len(common), "mean_delta_over_runs": aggregate,
               "runs": runs, "rows": rows,
               "excluded_baseline": [list(k) for k in sorted(baseline_only, key=str)],
               "excluded_probe": [list(k) for k in sorted(probe_only, key=str)]}
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
