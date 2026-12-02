"""Tests for held-out tool splits and evaluation helpers (Issue #2)."""

import copy

import numpy as np
import pytest

from effector_geometry.model import TRAIN_SHAPES, UNSEEN_SHAPES, Tool
from effector_geometry.splits import (
    EvaluationProtocol,
    SplitSpec,
    build_splits,
    compare_with_baseline,
    compute_path_tracking_metrics,
    default_split_specs,
    generate_split_tools,
    verify_splits_manifest,
)


def test_build_splits_creates_disjoint_reproducible_banks(tmp_path):
    specs = default_split_specs(
        train_count=3,
        seen_count=2,
        unseen_count=2,
        train_seed=100,
        seen_seed=500,
        unseen_seed=900,
    )
    out_a = tmp_path / "splits_a"
    out_b = tmp_path / "splits_b"
    manifest_a = build_splits(out_a, specs=specs, points=128)
    manifest_b = build_splits(out_b, specs=specs, points=128)
    assert manifest_a == manifest_b

    summary = verify_splits_manifest(out_a / "splits_manifest.json")
    assert summary["total_tools"] == 7
    assert set(summary["split_families"]["train"]) <= set(TRAIN_SHAPES)
    assert set(summary["split_families"]["test_seen"]) <= set(TRAIN_SHAPES)
    assert set(summary["split_families"]["test_unseen"]) == set(UNSEEN_SHAPES)

    for split_name, split_data in manifest_a["splits"].items():
        for entry in split_data["tools"]:
            loaded = Tool.load(out_a / entry["design_path"])
            assert loaded.digest == entry["digest"]
            surface = np.load(out_a / split_name / entry["directory"] / "surface.npz")
            assert surface["points"].shape == (128, 3)
            assert surface["normals"].shape == (128, 3)


def test_verify_splits_rejects_duplicate_digest_and_family_leakage():
    specs = default_split_specs(train_count=2, seen_count=2, unseen_count=2)
    train_tools, _ = generate_split_tools(specs[0])
    unseen_tools, _ = generate_split_tools(specs[2])
    valid_manifest = {
        "splits": {
            "train": {
                "count": 1,
                "allowed_heads": list(TRAIN_SHAPES),
                "tools": [
                    {
                        "seed": train_tools[0].seed,
                        "digest": train_tools[0].digest,
                        "topology": train_tools[0].topology,
                        "head_family": train_tools[0].topology.split(":")[-1],
                    }
                ],
            },
            "test_unseen": {
                "count": 1,
                "allowed_heads": list(UNSEEN_SHAPES),
                "tools": [
                    {
                        "seed": unseen_tools[0].seed,
                        "digest": unseen_tools[0].digest,
                        "topology": unseen_tools[0].topology,
                        "head_family": unseen_tools[0].topology.split(":")[-1],
                    }
                ],
            },
        }
    }
    verify_splits_manifest(valid_manifest)

    dup = copy.deepcopy(valid_manifest)
    dup["splits"]["test_unseen"]["tools"][0]["digest"] = train_tools[0].digest
    with pytest.raises(ValueError, match="Duplicate tool digest"):
        verify_splits_manifest(dup)

    leaked = copy.deepcopy(valid_manifest)
    fam = train_tools[0].topology.split(":")[-1]
    leaked["splits"]["test_unseen"]["allowed_heads"] = [fam]
    leaked["splits"]["test_unseen"]["tools"][0]["head_family"] = fam
    with pytest.raises(ValueError, match="shares geometry families"):
        verify_splits_manifest(leaked)


def test_split_generation_filters_invalid_panda_start_pose(tmp_path):
    panda_xml = tmp_path / "panda.xml"
    panda_xml.write_text(
        '<mujoco><compiler/><worldbody><body name="attachment" '
        'pos=".44 0 .1876" quat="0 1 0 0"><joint name="joint1" type="hinge"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    spec = SplitSpec("train", TRAIN_SHAPES, base_seed=1, count=2)
    tools, rejected = generate_split_tools(
        spec,
        panda_xml=panda_xml,
        start_joints={"joint1": 0.0},
    )
    assert len(tools) == 2
    assert any(r["seed"] == 1 for r in rejected)
    assert all(t.seed != 1 for t in tools)


def test_path_tracking_metrics_and_negative_controls():
    protocol = EvaluationProtocol(
        goal_position_tolerance_m=0.02,
        max_cross_track_error_m=0.025,
        checkpoint_tolerance_m=0.025,
    )
    t = np.linspace(0.0, 1.0, 9)
    curve = np.column_stack((0.50 + 0.14 * t, 0.04 * np.sin(np.pi * t)))

    good = compute_path_tracking_metrics(curve, curve, protocol=protocol)
    assert good["path_qualified"] is True
    assert good["all_checkpoints_in_order"] is True
    assert good["max_cross_track_error_m"] == pytest.approx(0.0, abs=1e-9)

    stationary = np.repeat(curve[:1], 20, axis=0)
    stat_metrics = compute_path_tracking_metrics(stationary, curve, protocol=protocol)
    assert stat_metrics["path_qualified"] is False
    assert stat_metrics["all_checkpoints_in_order"] is False
    assert stat_metrics["final_error_m"] > protocol.goal_position_tolerance_m

    chord = np.column_stack((0.50 + 0.14 * t, np.zeros_like(t)))
    chord_metrics = compute_path_tracking_metrics(chord, curve, protocol=protocol)
    assert chord_metrics["final_error_m"] == pytest.approx(0.0, abs=1e-9)
    assert chord_metrics["within_cross_track_limit"] is False
    assert chord_metrics["path_qualified"] is False


def test_compare_with_baseline_computes_gain_and_generalization_gap():
    geometry_runs = {
        "test_seen": [
            {
                "success": True,
                "final_error_m": 0.010,
                "mean_cross_track_error_m": 0.008,
                "max_cross_track_error_m": 0.015,
            },
            {
                "success": True,
                "final_error_m": 0.014,
                "mean_cross_track_error_m": 0.010,
                "max_cross_track_error_m": 0.018,
            },
        ],
        "test_unseen": [
            {
                "success": True,
                "final_error_m": 0.016,
                "mean_cross_track_error_m": 0.012,
                "max_cross_track_error_m": 0.020,
            },
            {
                "success": False,
                "final_error_m": 0.030,
                "mean_cross_track_error_m": 0.018,
                "max_cross_track_error_m": 0.032,
            },
        ],
    }
    baseline_runs = {
        "test_seen": [
            {
                "success": True,
                "final_error_m": 0.018,
                "mean_cross_track_error_m": 0.014,
                "max_cross_track_error_m": 0.022,
            },
            {
                "success": False,
                "final_error_m": 0.042,
                "mean_cross_track_error_m": 0.026,
                "max_cross_track_error_m": 0.045,
            },
        ],
        "test_unseen": [
            {
                "success": False,
                "final_error_m": 0.050,
                "mean_cross_track_error_m": 0.030,
                "max_cross_track_error_m": 0.055,
            },
            {
                "success": False,
                "final_error_m": 0.060,
                "mean_cross_track_error_m": 0.035,
                "max_cross_track_error_m": 0.065,
            },
        ],
    }
    report = compare_with_baseline(geometry_runs, baseline_runs)
    assert report["geometry_vs_no_geometry"]["test_seen"]["success_rate_gain"] == pytest.approx(0.5)
    assert report["geometry_vs_no_geometry"]["test_unseen"]["success_rate_gain"] == pytest.approx(
        0.5
    )
    assert report["generalization_gaps"]["geometry"][
        "seen_minus_unseen_success_rate"
    ] == pytest.approx(0.5)
