"""Reproducible train, test_seen, and test_unseen tool banks and metrics (Issue #2)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .generator import generate
from .geometry import sample_surface
from .mjcf import inspection_xml, tool_xml
from .model import (
    ALL_SHAPES,
    TRAIN_SHAPES,
    UNSEEN_SHAPES,
    GeneratorConfig,
    Tool,
)
from .panda import PUSHING_START_JOINTS


@dataclass(frozen=True)
class SplitSpec:
    name: str
    heads: tuple[str, ...]
    base_seed: int
    count: int


@dataclass(frozen=True)
class EvaluationProtocol:
    """Frozen evaluation thresholds, seeds, and baseline comparison rules."""

    goal_position_tolerance_m: float = 0.02
    goal_speed_tolerance_m_s: float = 0.02
    disk_height_target_m: float = 0.015
    disk_height_tolerance_m: float = 0.01
    min_upright_cos: float = 0.95
    max_cross_track_error_m: float = 0.025
    checkpoint_tolerance_m: float = 0.025
    stable_hold_time_s: float = 0.3
    episode_length_s: float = 10.0
    eval_seeds: tuple[int, ...] = (101, 202, 303)
    episodes_per_tool: int = 32
    surface_points: int = 128
    point_features: tuple[str, ...] = ("x", "y", "z", "nx", "ny", "nz")
    point_frame: str = "tool_mount"

    def to_dict(self) -> dict:
        return asdict(self)


def default_split_specs(
    train_count: int = 64,
    seen_count: int = 24,
    unseen_count: int = 24,
    train_seed: int = 1000,
    seen_seed: int = 5000,
    unseen_seed: int = 9000,
) -> tuple[SplitSpec, SplitSpec, SplitSpec]:
    if min(train_count, seen_count, unseen_count) <= 0:
        raise ValueError("Split counts must be positive")
    if min(train_seed, seen_seed, unseen_seed) < 0:
        raise ValueError("Split base seeds must be non-negative")
    return (
        SplitSpec("train", TRAIN_SHAPES, train_seed, train_count),
        SplitSpec("test_seen", TRAIN_SHAPES, seen_seed, seen_count),
        SplitSpec("test_unseen", UNSEEN_SHAPES, unseen_seed, unseen_count),
    )


def head_family(tool: Tool) -> str:
    return tool.topology.split(":")[-1]


def generate_split_tools(
    spec: SplitSpec,
    *,
    max_segments: int = 4,
    panda_xml: Path | None = None,
    start_joints: dict[str, float] | None = None,
    exclude_digests: set[str] | None = None,
    exclude_seeds: set[int] | None = None,
    max_candidates: int | None = None,
) -> tuple[list[Tool], list[dict]]:
    """Sample validated tools for a split with digest deduplication and family coverage."""
    from .validation import validate

    if spec.count <= 0:
        raise ValueError("Split count must be positive")
    if not spec.heads or set(spec.heads) - set(ALL_SHAPES):
        raise ValueError(f"Unsupported split heads: {spec.heads}")

    seen_digests = set(exclude_digests or ())
    used_seeds = set(exclude_seeds or ())
    joints = start_joints or PUSHING_START_JOINTS
    limit = max_candidates or max(spec.count * 25, 200)

    if panda_xml is not None:
        from .mjlab_scene import validate_start
    else:
        validate_start = None

    tools: list[Tool] = []
    rejected: list[dict] = []
    family_counts = {shape: 0 for shape in spec.heads}

    seed = spec.base_seed
    candidates_tried = 0
    while len(tools) < spec.count:
        if candidates_tried >= limit:
            raise RuntimeError(
                f"Could not populate split '{spec.name}' ({len(tools)}/{spec.count}) "
                f"after {candidates_tried} candidates"
            )
        if seed in used_seeds:
            seed += 1
            continue
        candidates_tried += 1
        current_seed = seed
        seed += 1

        remaining_slots = spec.count - len(tools)
        missing_families = [s for s, c in family_counts.items() if c == 0]
        if (
            spec.count >= len(spec.heads)
            and missing_families
            and remaining_slots <= len(missing_families)
        ):
            target_heads = (missing_families[0],)
        else:
            target_heads = spec.heads

        cfg = GeneratorConfig(heads=target_heads, max_segments=max_segments)
        tool = generate(current_seed, cfg)
        if tool.digest in seen_digests:
            rejected.append({"seed": current_seed, "reason": "duplicate_digest"})
            continue

        validate(tool)
        if validate_start is not None and panda_xml is not None:
            try:
                validate_start(panda_xml, tool, joints)
            except ValueError as exc:
                rejected.append({"seed": current_seed, "reason": str(exc)})
                continue

        seen_digests.add(tool.digest)
        used_seeds.add(current_seed)
        family_counts[head_family(tool)] = family_counts.get(head_family(tool), 0) + 1
        tools.append(tool)

    return tools, rejected


def build_splits(
    out: Path,
    *,
    specs: tuple[SplitSpec, ...] | None = None,
    points: int = 1024,
    max_segments: int = 4,
    panda_xml: Path | None = None,
    protocol: EvaluationProtocol | None = None,
) -> dict:
    """Export reproducible train, test_seen, and test_unseen tool banks and manifest."""
    from .validation import validate

    if points <= 0:
        raise ValueError("points must be positive")
    specs = specs or default_split_specs()
    protocol = protocol or EvaluationProtocol()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "splits_manifest.json").exists() or any((out / s.name).exists() for s in specs):
        raise FileExistsError(f"Splits directory already exists: {out}; choose a new --out")

    seen_digests: set[str] = set()
    used_seeds: set[int] = set()
    split_records: dict[str, dict] = {}

    for spec in specs:
        tools, rejected = generate_split_tools(
            spec,
            max_segments=max_segments,
            panda_xml=panda_xml,
            exclude_digests=seen_digests,
            exclude_seeds=used_seeds,
        )
        split_dir = out / spec.name
        split_dir.mkdir(parents=True, exist_ok=False)
        entries = []
        for tool in tools:
            checks = validate(tool)
            folder = split_dir / f"seed_{tool.seed:06d}"
            folder.mkdir()
            tool.save(folder / "design.json")
            (folder / "tool.xml").write_text(tool_xml(tool), encoding="utf-8")
            (folder / "scene.xml").write_text(inspection_xml(tool), encoding="utf-8")
            pts, normals, part_ids = sample_surface(tool, points, tool.seed + 1_000_003)
            np.savez_compressed(
                folder / "surface.npz",
                points=pts,
                normals=normals,
                part_ids=part_ids,
                frame="mount",
                units="metres",
            )
            (folder / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
            entries.append(
                {
                    "seed": tool.seed,
                    "directory": folder.name,
                    "design_path": f"{spec.name}/{folder.name}/design.json",
                    "digest": tool.digest,
                    "topology": tool.topology,
                    "head_family": head_family(tool),
                    "parts": len(tool.parts),
                }
            )
        (split_dir / "manifest.json").write_text(
            json.dumps({"schema_version": 1, "split": spec.name, "tools": entries}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        family_breakdown: dict[str, int] = {}
        for item in entries:
            fam = item["head_family"]
            family_breakdown[fam] = family_breakdown.get(fam, 0) + 1
        split_records[spec.name] = {
            "base_seed": spec.base_seed,
            "count": len(entries),
            "allowed_heads": list(spec.heads),
            "family_counts": family_breakdown,
            "rejected_candidates": rejected,
            "tools": entries,
        }

    manifest = {
        "schema_version": 1,
        "panda_start_validated": panda_xml is not None,
        "surface_points_exported": points,
        "protocol": protocol.to_dict(),
        "splits": split_records,
    }
    verify_splits_manifest(manifest)
    manifest_path = out / "splits_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_splits_manifest(manifest_or_path: dict | Path) -> dict:
    """Verify split disjointness, digest uniqueness, and seen/unseen family separation."""
    if isinstance(manifest_or_path, Path):
        manifest = json.loads(manifest_or_path.read_text(encoding="utf-8"))
    else:
        manifest = manifest_or_path

    splits = manifest.get("splits", {})
    if not splits:
        raise ValueError("Splits manifest contains no splits")

    all_digests: set[str] = set()
    all_seeds: set[int] = set()
    split_families: dict[str, set[str]] = {}

    for split_name, split_data in splits.items():
        allowed = set(split_data.get("allowed_heads", ()))
        tools = split_data.get("tools", ())
        if len(tools) != split_data.get("count", len(tools)):
            raise ValueError(f"Split {split_name} count mismatch")
        fams: set[str] = set()
        for entry in tools:
            digest = entry["digest"]
            seed = int(entry["seed"])
            fam = entry.get("head_family") or entry["topology"].split(":")[-1]
            if digest in all_digests:
                raise ValueError(f"Duplicate tool digest across or within splits: {digest}")
            if seed in all_seeds:
                raise ValueError(f"Duplicate tool seed across or within splits: {seed}")
            if allowed and fam not in allowed:
                raise ValueError(
                    f"Tool seed {seed} in {split_name} has family '{fam}' outside {sorted(allowed)}"
                )
            all_digests.add(digest)
            all_seeds.add(seed)
            fams.add(fam)
        split_families[split_name] = fams

    if "train" in split_families and "test_unseen" in split_families:
        overlap = split_families["train"] & split_families["test_unseen"]
        if overlap:
            raise ValueError(f"test_unseen shares geometry families with train: {sorted(overlap)}")

    return {
        "total_tools": len(all_digests),
        "unique_digests": len(all_digests),
        "unique_seeds": len(all_seeds),
        "split_families": {k: sorted(v) for k, v in split_families.items()},
    }


def compute_path_tracking_metrics(
    trace_xy: np.ndarray,
    path_xy: np.ndarray,
    *,
    protocol: EvaluationProtocol | None = None,
) -> dict[str, float | bool]:
    """Compute cross-track error, ordered checkpoint progress, and endpoint error."""
    protocol = protocol or EvaluationProtocol()
    trace = np.asarray(trace_xy, dtype=float)
    path = np.asarray(path_xy, dtype=float)
    if trace.ndim != 2 or trace.shape[1] != 2 or len(trace) == 0:
        raise ValueError("trace_xy must have shape (T, 2) with T >= 1")
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("path_xy must have shape (M, 2) with M >= 2")

    seg_start = path[:-1]
    seg_end = path[1:]
    seg_vec = seg_end - seg_start
    seg_len_sq = np.sum(seg_vec * seg_vec, axis=1).clip(min=1e-12)

    rel = trace[:, None, :] - seg_start[None, :, :]
    t = np.sum(rel * seg_vec[None, :, :], axis=-1) / seg_len_sq[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = seg_start[None, :, :] + t[:, :, None] * seg_vec[None, :, :]
    dists = np.linalg.norm(trace[:, None, :] - proj, axis=-1)
    cross_track = dists.min(axis=1)

    next_idx = 0
    for pt in trace:
        while next_idx < len(path) and (
            np.linalg.norm(pt - path[next_idx]) <= protocol.checkpoint_tolerance_m
        ):
            next_idx += 1

    completion = float(next_idx) / float(len(path))
    all_checkpoints_in_order = next_idx == len(path)
    max_cte = float(cross_track.max())
    mean_cte = float(cross_track.mean())
    final_error = float(np.linalg.norm(trace[-1] - path[-1]))
    within_corridor = max_cte <= protocol.max_cross_track_error_m

    return {
        "mean_cross_track_error_m": mean_cte,
        "max_cross_track_error_m": max_cte,
        "final_error_m": final_error,
        "checkpoints_reached": int(next_idx),
        "total_checkpoints": int(len(path)),
        "path_completion": completion,
        "all_checkpoints_in_order": bool(all_checkpoints_in_order),
        "within_cross_track_limit": bool(within_corridor),
        "path_qualified": bool(
            all_checkpoints_in_order
            and within_corridor
            and final_error <= protocol.goal_position_tolerance_m
        ),
    }


def summarize_split_metrics(episodes: list[dict]) -> dict[str, float | int]:
    """Aggregate episode evaluation metrics for a single split."""
    if not episodes:
        raise ValueError("episodes list must not be empty")
    success = np.asarray([float(bool(e["success"])) for e in episodes], dtype=float)
    final_err = np.asarray([float(e["final_error_m"]) for e in episodes], dtype=float)
    summary: dict[str, float | int] = {
        "num_episodes": len(episodes),
        "success_rate": float(success.mean()),
        "mean_final_error_m": float(final_err.mean()),
        "median_final_error_m": float(np.median(final_err)),
        "p90_final_error_m": float(np.quantile(final_err, 0.9)),
        "max_final_error_m": float(final_err.max()),
    }
    if all("mean_cross_track_error_m" in e for e in episodes):
        mean_cte = np.asarray([float(e["mean_cross_track_error_m"]) for e in episodes])
        max_cte = np.asarray([float(e["max_cross_track_error_m"]) for e in episodes])
        summary["mean_cross_track_error_m"] = float(mean_cte.mean())
        summary["max_cross_track_error_m"] = float(max_cte.max())
    return summary


def compare_with_baseline(
    geometry_by_split: dict[str, list[dict]],
    baseline_by_split: dict[str, list[dict]],
) -> dict:
    """Compare geometry-conditioned policy against the matched no-geometry baseline."""
    geometry_summary = {
        split: summarize_split_metrics(eps) for split, eps in geometry_by_split.items()
    }
    baseline_summary = {
        split: summarize_split_metrics(eps) for split, eps in baseline_by_split.items()
    }
    deltas = {}
    for split in sorted(set(geometry_summary) & set(baseline_summary)):
        g = geometry_summary[split]
        b = baseline_summary[split]
        delta: dict[str, float] = {
            "success_rate_gain": float(g["success_rate"]) - float(b["success_rate"]),
            "mean_final_error_reduction_m": float(b["mean_final_error_m"])
            - float(g["mean_final_error_m"]),
        }
        if "mean_cross_track_error_m" in g and "mean_cross_track_error_m" in b:
            delta["mean_cross_track_error_reduction_m"] = float(
                b["mean_cross_track_error_m"]
            ) - float(g["mean_cross_track_error_m"])
        deltas[split] = delta

    gaps = {}
    for label, summary in (("geometry", geometry_summary), ("no_geometry", baseline_summary)):
        if "test_seen" in summary and "test_unseen" in summary:
            seen = summary["test_seen"]
            unseen = summary["test_unseen"]
            gaps[label] = {
                "seen_minus_unseen_success_rate": float(seen["success_rate"])
                - float(unseen["success_rate"]),
                "unseen_minus_seen_final_error_m": float(unseen["mean_final_error_m"])
                - float(seen["mean_final_error_m"]),
            }

    return {
        "geometry": geometry_summary,
        "no_geometry": baseline_summary,
        "geometry_vs_no_geometry": deltas,
        "generalization_gaps": gaps,
    }
