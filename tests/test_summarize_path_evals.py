"""Check the seed-level summary of path-tracking evaluations."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_path_evals.py"


@pytest.fixture
def summary_module():
    spec = importlib.util.spec_from_file_location("summarize_path_evals", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_eval(
    root, run, stamp, success, completion=1.0, scenarios="path_eval_seed2002_n4.json", clip=1.0
):
    folder = root / f"{run}_model_999_{stamp}"
    folder.mkdir()
    family = {
        "success": success,
        "max_cross_track_m": [0.01, 0.02, 0.03, 0.04],
        "completion": [completion] * 4,
    }
    report = {
        "checkpoint": f"outputs/runs/panda_pushing/{run}/model_999.pt",
        "scenarios": f"outputs/scenarios/{scenarios}",
        "families": {"straight": family, "curve": family},
        "clip_actions": clip,
    }
    (folder / "results.json").write_text(json.dumps(report))
    return folder / "results.json"


def test_groups_by_setting_and_reports_seed_spread(summary_module, tmp_path):
    low_entropy = "2026-11-17_06-35-15_path_ent0.001_tool15_abc_seed"
    files = [
        write_eval(tmp_path, f"{low_entropy}1", "20261117-080000", [True, True, False, False]),
        write_eval(tmp_path, f"{low_entropy}2", "20261117-080100", [True, True, True, True]),
        write_eval(tmp_path, "2026-11-17_07-26-18_path_tool15_abc_seed1", "20261117-080200",
                   [False] * 4, completion=0.05),
    ]
    summary = summary_module.summarize(summary_module.load(files))
    low = summary["path_ent0.001_tool15_abc model_999"]
    assert low["seeds"] == [1, 2]
    assert low["straight"]["success_mean"] == pytest.approx(0.75)
    assert low["straight"]["success_std"] == pytest.approx(0.3535534)
    assert low["straight"]["median_cross_track_m"] == pytest.approx(0.025)
    assert low["stalled_seeds"] == []
    assert summary["path_tool15_abc model_999"]["stalled_seeds"] == [1]


def test_latest_evaluation_per_seed_and_scenario_filter(summary_module, tmp_path):
    run = "2026-11-17_04-31-39_path_tool15_abc_seed1"
    files = [
        write_eval(tmp_path, run, "20261117-090000", [True] * 4),
        write_eval(tmp_path, run, "20261117-050000", [False] * 4),
        write_eval(tmp_path, "path_tool15_abc_seed2", "20261117-090500", [True] * 4,
                   scenarios="path_eval_seed1001.json"),
    ]
    evaluations = summary_module.load(files, scenarios="path_eval_seed2002_n4.json")
    entry = summary_module.summarize(evaluations)["path_tool15_abc model_999"]
    assert entry["seeds"] == [1]
    assert entry["replaced_evaluations"] == 1
    assert entry["curve"]["success_mean"] == 1.0


def test_action_limit_evaluations_form_their_own_group(summary_module, tmp_path):
    run = "2026-11-17_08-32-09_path_ent0.002_tool15_abc_seed1"
    files = [
        write_eval(tmp_path, run, "20261117-100000", [True, False, False, False]),
        write_eval(tmp_path, run, "20261117-100100", [True] * 4, clip=0.7),
    ]
    summary = summary_module.summarize(summary_module.load(files))
    assert summary["path_ent0.002_tool15_abc model_999"]["straight"]["success_mean"] == 0.25
    assert summary["path_ent0.002_tool15_abc model_999 clip0.7"]["straight"]["success_mean"] == 1.0
