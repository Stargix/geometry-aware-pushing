"""Check the per-episode measures of the trace analysis on synthetic traces."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_traces.py"


@pytest.fixture
def analysis():
    spec = importlib.util.spec_from_file_location("analyze_traces", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PATH = np.stack([np.linspace(0.0, 0.2, 65), np.zeros(65)], axis=1)  # 20 cm along x


def trace_with_bump(at_fraction, height=0.02, steps=200, wait=10):
    """Disk waits, then moves along the path with a cross-track bump at a fraction."""
    x = np.concatenate([np.zeros(wait), np.linspace(0.0, 0.2, steps - wait)])
    y = height * np.exp(-(((x / 0.2) - at_fraction) / 0.05) ** 2)
    return np.stack([x, y], axis=1)


def test_early_error_then_recovery(analysis):
    m = analysis.episode_measures(trace_with_bump(0.1), PATH)
    # Waits 10 steps, then moves ~1 mm per step: 5 mm are reached within 6 more steps.
    assert m["engaged"] and 10 * analysis.STEP_DT < m["engage_s"] <= 16 * analysis.STEP_DT
    assert m["worst_fraction"] == pytest.approx(0.1, abs=0.02)
    assert m["early_error"] == pytest.approx(0.02, abs=1e-3)
    assert m["late_error"] < 0.01


def test_late_error(analysis):
    m = analysis.episode_measures(trace_with_bump(0.7), PATH)
    assert m["worst_fraction"] == pytest.approx(0.7, abs=0.02)
    assert m["early_error"] < 0.001 and m["late_error"] == pytest.approx(0.02, abs=1e-3)


def test_disk_that_never_moves(analysis):
    m = analysis.episode_measures(np.zeros((50, 2)), PATH)
    assert not m["engaged"] and math.isnan(m["engage_s"]) and math.isnan(m["early_error"])


def test_outcomes_follow_the_success_rule_and_the_trace(analysis):
    assert analysis.outcome("success", True) == "success"
    assert analysis.outcome("cross-track 3.1 cm", True) == "left_path"
    assert analysis.outcome("checkpoints 2/4", True) == "stopped_short"
    assert analysis.outcome("checkpoints 0/4", False) == "never_moved"
    assert analysis.outcome("no stable finish", True) == "no_stable_finish"
    with pytest.raises(ValueError):
        analysis.outcome("something else", True)


def test_checkpoint_measures_and_policy_labels(analysis, tmp_path):
    folder = tmp_path / "run_lstm_tools16_x_seed4_model_999_tool203_eval"
    folder.mkdir()
    for family in analysis.FAMILIES:
        trace = np.stack([trace_with_bump(0.1), np.zeros((200, 2))], axis=1)  # (T, 2 episodes, 2)
        lat_err = np.linspace(1.0, 0.2, 200)[:, None].repeat(2, axis=1)
        np.savez(
            folder / f"{family}_traces.npz",
            trace=trace,
            path=np.stack([PATH, PATH]),
            latent_error=lat_err,
        )
    report = {
        "checkpoint": "outputs/runs/panda_pushing/2026_path_lstm_tools16_x_seed4/model_999.pt",
        "scenarios": "outputs/scenarios/path_eval_seed2002_n128.json",
        "tool_seed": 203, "policy": "lstm", "geometry_obs": False,
        "families": {
            f: {"success": [True, False], "reasons": ["success", "checkpoints 0/4"]}
            for f in analysis.FAMILIES
        },
    }
    (folder / "results.json").write_text(json.dumps(report))
    row = analysis.checkpoint_measures(folder)
    assert (row["policy"], row["tool"], row["seed"]) == ("memory", 203, 4)
    assert row["success"] == 0.5 and row["engaged"] == 0.5
    assert row["worst_in_first_quarter"] == 1.0
    assert row["share_success"] == 0.5 and row["share_never_moved"] == 0.5
    assert row["share_stopped_short"] == 0.0
    assert analysis.policy_name({"policy": "mlp", "geometry_obs": True}) == "geometry"
    assert analysis.policy_name({"policy": "pointnet", "geometry_obs": True}) == "pointnet"
    assert analysis.policy_name({"policy": "rma", "geometry_obs": False}) == "rma"
    assert analysis.policy_name({"policy": "rma_tcn", "geometry_obs": False}) == "rma_tcn"
    assert analysis.policy_name({"policy": "mlp"}) == "blind"
    assert row["latent_t0"] == pytest.approx(1.0)
    assert row["latent_post_contact"] < row["latent_pre_contact"] <= 1.0
