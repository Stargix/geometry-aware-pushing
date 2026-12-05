"""Check the protocol v9 analyses: start offsets, failure breakdown and training curves per bank."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failure_categories_follow_the_v4_breakdown():
    breakdown = load("failure_breakdown")
    assert breakdown.category(True, 0.01, 1.0) == "success"
    assert breakdown.category(False, 0.028, 1.0) == "near_miss"
    assert breakdown.category(False, 0.028, 0.75) == "off_2p5_3p5"  # a checkpoint missed
    assert breakdown.category(False, 0.033, 1.0) == "off_2p5_3p5"
    assert breakdown.category(False, 0.050, 1.0) == "off_path"
    assert breakdown.category(False, 0.010, 0.5) == "short"
    assert breakdown.category(False, 0.010, 1.0) == "no_stable_finish"


def test_failure_breakdown_tells_banks_apart_and_averages_tools_then_seeds(tmp_path, monkeypatch,
                                                                          capsys):  # fmt: skip
    breakdown = load("failure_breakdown")

    def write(name, run, tool, success):
        folder = tmp_path / name
        folder.mkdir()
        family = {"success": success, "max_cross_track_m": [0.01 if s else 0.028 for s in success],
                  "completion": [1.0] * len(success)}  # fmt: skip
        (folder / "results.json").write_text(json.dumps({
            "checkpoint": f"outputs/runs/panda_pushing/{run}/model_999.pt",
            "scenarios": "outputs/path_eval_seed2002_n128.json", "tool_seed": tool,
            "policy": "lstm_pointnet64_xyz", "probe": None,
            "families": {"straight": family, "curve": family}}))  # fmt: skip

    natural = "2026-12-03_01-00-00_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256_ab"
    stretch = "2026-12-03_02-00-00_stretch_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256_cd"
    write("a", f"{natural}_seed1", 200, [True, False])
    write("b", f"{natural}_seed1", 201, [True, True])
    write("c", f"{stretch}_seed1", 200, [False, False])
    out = tmp_path / "breakdown.json"
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "*"), "--out", str(out)])
    breakdown.main()
    report = json.loads(out.read_text())
    held = report["memory_pointnet, 256 tools"]["held-out tools"]
    assert held["success"] == pytest.approx(0.75) and held["near_miss"] == pytest.approx(0.25)
    assert held["near_miss_of_failures"] == pytest.approx(1.0) and held["tools"] == 2
    assert report["memory_pointnet, stretched 256"]["held-out tools"]["success"] == 0.0
    assert "== memory_pointnet, stretched 256" in capsys.readouterr().out


def test_training_curves_can_be_grouped_by_bank():
    curves = load("plot_training_curves")
    run = "2026-12-03_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256_ab_seed1"
    assert curves.arm_of(run) == "memory_pointnet, 256 tools"
    assert curves.arm_of("stretch_" + run) == "memory_pointnet, stretched 256"
    assert curves.arm_of(run.replace("geo_lstm_", "geo_")) == "pointnet64_xyz, 256 tools"
    assert curves.arm_of("path_limit_cs0.5_lstm_ent0.002_x_seed1") == "memory"


def test_offset_probe_separates_the_height_from_any_move(tmp_path, monkeypatch, capsys):
    offsets = load("analyze_offset_probe")
    from effector_geometry.protocol import OFFSET_EVAL_TOOLS, OFFSET_PROBES

    tools = OFFSET_EVAL_TOOLS[:4]
    normal = [0.8, 0.7, 0.75]
    groups = {}
    for frag in ("geo_lstm_pointnet64_xyz", "geo_pointnet64_xyz", "lstm"):
        setting = f"path_limit_cs0.5_{frag}_ent0.002_tools256_abc"
        for t in tools:
            entry = {"seeds": [1, 2, 3], "straight": {"success_per_seed": normal},
                     "curve": {"success_per_seed": normal}}  # fmt: skip
            groups[f"{setting} model_999 on tool{t}"] = entry
            for probe in OFFSET_PROBES:
                k = int(probe[-1]) / 100
                # Every arm loses 1 point per cm of any move; memory loses 2 more per cm raised.
                loss = k + (2 * k if frag == "lstm" and "raise" in probe else 0.0)
                probed = [v - loss for v in normal]
                groups[f"{setting} model_999 probe-{probe} on tool{t}"] = {
                    **entry, "straight": {"success_per_seed": probed},
                    "curve": {"success_per_seed": probed}}  # fmt: skip
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"groups": groups, "tool_sets": {}}))
    out = tmp_path / "offset.json"
    monkeypatch.setattr("sys.argv", ["x", str(summary), "--out", str(out)])
    offsets.main()
    report = json.loads(out.read_text())
    assert report["tools"] == sorted(tools) and len(report["missing"]) == len(OFFSET_EVAL_TOOLS) - 4
    assert report["changes"]["pointnet64_xyz"]["start_back9"]["difference"] == pytest.approx(-0.09)
    assert report["beyond_control"]["memory"]["start_raise9"]["difference"] == pytest.approx(-0.18)
    assert report["beyond_control"]["memory"]["start_back9"]["difference"] == pytest.approx(0.0)
    height = report["height_beyond_control"]["memory"]
    assert height["3 cm"]["difference"] == pytest.approx(-0.06)
    assert height["mean"]["difference"] == pytest.approx(-0.12)
    assert report["height_beyond_control"]["memory_pointnet"]["mean"]["difference"] == (
        pytest.approx(0.0)
    )
    assert "test tools whose own start is the standard posture" in capsys.readouterr().out
