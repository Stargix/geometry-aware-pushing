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


def test_unfinished_evaluations_are_skipped(summary_module, tmp_path, capsys):
    done = write_eval(tmp_path, "path_tool15_abc_seed1", "20261125-040000", [True] * 4)
    running = tmp_path / "path_tool15_abc_seed2_model_999_20261125-043217"
    running.mkdir()  # a parallel job's evaluation that has not written results.json yet
    evaluations = summary_module.load([done, running / "results.json"])
    assert [e["seed"] for e in evaluations] == [1]
    assert "Skipping unfinished evaluation" in capsys.readouterr().out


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


def write_tool_eval(root, seed, tool, straight, curve, probe=None):
    run = f"2026-01-01_00-00-00_path_limit_geo_tools16_abc_seed{seed}"
    folder = root / f"{run}_model_999_tool{tool}{f'_probe-{probe}' if probe else ''}"
    folder.mkdir()

    def family(success):
        return {
            "success": success,
            "max_cross_track_m": [0.01] * len(success),
            "completion": [1.0] * len(success),
        }

    report = {
        "checkpoint": f"outputs/runs/panda_pushing/{run}/model_999.pt",
        "scenarios": "outputs/scenarios/path_eval_seed2002_n128.json",
        "families": {"straight": family(straight), "curve": family(curve)},
        "tool_seed": tool,
        "mesh_parts": True,
        "probe": probe,
    }
    (folder / "results.json").write_text(json.dumps(report))
    return folder / "results.json"


def test_probe_evaluations_form_their_own_tool_set_groups(summary_module, tmp_path):
    files = []
    for seed in (1, 2, 3):
        for tool in (400, 401):
            files.append(write_tool_eval(tmp_path, seed, tool, [True] * 4, [True] * 4))
            files.append(
                write_tool_eval(tmp_path, seed, tool, [True, False] * 2, [True] * 4, "cloud_noise")
            )
    summary = summary_module.summarize(summary_module.load(files))
    assert "path_limit_geo_tools16_abc model_999 probe-cloud_noise on tool400" in summary
    # The confirmation sets are aggregated by default; 2 of their 16 tools are present.
    aggregates = summary_module.aggregate_tool_sets(summary)
    normal = aggregates[
        "path_limit_geo_tools16_abc model_999 on confirmation held-out tools (2 of 16)"
    ]
    probed = aggregates[
        "path_limit_geo_tools16_abc model_999 probe-cloud_noise on confirmation held-out tools "
        "(2 of 16)"
    ]
    assert normal["both"]["per_seed"] == [1.0] * 3 and probed["both"]["per_seed"] == [0.75] * 3
    # Every probe label is paired with its normal label, seed by seed.
    differences = summary_module.probe_differences(aggregates)
    label = (
        "path_limit_geo_tools16_abc model_999 probe-cloud_noise on confirmation held-out tools "
        "(2 of 16)"
    )
    assert set(differences) == {label}
    assert differences[label]["normal"] == (
        "path_limit_geo_tools16_abc model_999 on confirmation held-out tools (2 of 16)"
    )
    assert differences[label]["seeds"] == [1, 2, 3]
    assert differences[label]["difference"] == pytest.approx(-0.25)


def test_a_probe_on_some_of_a_sets_tools_is_compared_on_those_tools(summary_module, tmp_path):
    # Tool 401 has no evaluation under the probe (no surface in its region); the
    # normal evaluation is 1.0 on tool 400 and 0.5 on tool 401.
    files = []
    for seed in (1, 2, 3):
        files.append(write_tool_eval(tmp_path, seed, 400, [True] * 4, [True] * 4))
        files.append(write_tool_eval(tmp_path, seed, 401, [True, False] * 2, [True, False] * 2))
        files.append(write_tool_eval(tmp_path, seed, 400, [True] * 2 + [False] * 2, [True] * 4,
                                     "cloud_support"))  # fmt: skip
    aggregates = summary_module.aggregate_tool_sets(
        summary_module.summarize(summary_module.load(files))
    )
    differences = summary_module.probe_differences(aggregates)
    label = (
        "path_limit_geo_tools16_abc model_999 probe-cloud_support on confirmation held-out "
        "tools (1 of 16)"
    )
    result = differences[label]
    assert result["normal"] == (
        "path_limit_geo_tools16_abc model_999 on confirmation held-out tools (2 of 16)"
    )
    # Compared with the normal evaluation on tool 400 alone (1.0), not the set's 0.75.
    assert result["tools"] == [400]
    assert result["difference"] == pytest.approx(-0.25)


def test_paired_bootstrap_uses_the_per_seed_differences(summary_module):
    # Seeds differ a lot, but the probe lowers every seed by about 10 points.
    normal = [0.9, 0.5, 0.7, 0.3, 0.8]
    probed = [0.81, 0.39, 0.6, 0.21, 0.69]
    paired = summary_module.bootstrap_paired_difference(probed, normal)
    unpaired = summary_module.bootstrap_difference(probed, normal)
    assert paired["difference"] == pytest.approx(-0.1) == unpaired["difference"]
    assert paired["excludes_zero"] and not unpaired["excludes_zero"]
    with pytest.raises(ValueError):
        summary_module.bootstrap_paired_difference(probed, normal[:4])


def test_multi_tool_evaluations_are_averaged_over_each_tool_set(summary_module, tmp_path):
    files = []
    # Seed 1: tool 200 all straight paths succeed, tool 201 none; curves half each.
    files.append(write_tool_eval(tmp_path, 1, 200, [True] * 4, [True, True, False, False]))
    files.append(write_tool_eval(tmp_path, 1, 201, [False] * 4, [True, True, False, False]))
    # Seed 2: everything succeeds on both tools.
    files.append(write_tool_eval(tmp_path, 2, 200, [True] * 4, [True] * 4))
    files.append(write_tool_eval(tmp_path, 2, 201, [True] * 4, [True] * 4))
    summary = summary_module.summarize(summary_module.load(files))
    assert "path_limit_geo_tools16_abc model_999 on tool200" in summary
    sets = {"held-out tools": (200, 201), "training tools": (100,)}
    aggregates = summary_module.aggregate_tool_sets(summary, sets)
    entry = aggregates["path_limit_geo_tools16_abc model_999 on held-out tools"]
    assert entry["complete"] and entry["seeds"] == [1, 2]
    assert entry["straight"]["per_seed"] == [0.5, 1.0]
    assert entry["curve"]["per_seed"] == [0.5, 1.0]
    assert entry["both"]["mean"] == pytest.approx(0.75)
    # A set with no evaluated tool is left out; a partial one would be labelled.
    assert not any("training tools" in label for label in aggregates)
    partial = summary_module.aggregate_tool_sets(summary, {"held-out tools": (200, 201, 202)})
    assert list(partial) == ["path_limit_geo_tools16_abc model_999 on held-out tools (2 of 3)"]


def test_bootstrap_difference_separates_clear_gaps_from_noise(summary_module):
    clear = summary_module.bootstrap_difference([0.9, 0.92, 0.91, 0.93], [0.7, 0.72, 0.71, 0.69])
    assert clear["difference"] == pytest.approx(0.21) and clear["excludes_zero"]
    assert clear["low"] > 0.15
    noisy = summary_module.bootstrap_difference([0.9, 0.5, 0.8, 0.6], [0.7, 0.9, 0.4, 0.8])
    assert not noisy["excludes_zero"]


def test_tool_bootstrap_widens_the_interval_when_tools_disagree(summary_module):
    # Policy A is better on half the tools and worse on the other half; seeds agree.
    a = [[0.9] * 10] * 4 + [[0.3] * 10] * 4
    b = [[0.5] * 10] * 8
    seeds_only = summary_module.bootstrap_difference(
        [sum(col) / 8 for col in zip(*a)], [sum(col) / 8 for col in zip(*b)]
    )
    tools = summary_module.bootstrap_difference_tools(a, b)
    assert seeds_only["difference"] == pytest.approx(0.1) == tools["difference"]
    assert seeds_only["excludes_zero"] and not tools["excludes_zero"]
    with pytest.raises(ValueError):
        summary_module.bootstrap_difference_tools(a, b[:4])
