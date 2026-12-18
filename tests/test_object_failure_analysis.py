"""Contact diagnostics use simulator contacts, not disk displacement as a proxy."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_object_failures import metrics  # noqa: E402


def test_contact_and_movement_are_independent():
    contact = np.array([[False, False], [True, False], [False, False]])
    trace = np.zeros((3, 2, 2))
    trace[2, 1, 0] = 0.01
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (3, 2, 1))
    result = metrics({"contact": contact, "trace": trace, "success": np.array([False, True]),
                      "object_quat_w": quat, "success_step": np.array([-1, 2]),
                      "reasons": ["checkpoints 0/4", "success"]})
    assert result["contact"] == 0.5
    assert result["moved_5mm"] == 0.5
    assert result["contact_then_failure"] == 0.5
    assert result["mean_contact_breaks"] == 0.5
    assert result["mean_max_rotation_deg"] == 0.0


def test_diagnostic_comparison_pairs_and_rejects_mismatched_paths(tmp_path):
    paths = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    report = {"checkpoint": "/run_seed1/model_999.pt", "tool_seed": 200, "design": None,
              "scenarios": "frozen.json", "policy": "lstm", "seed": 123,
              "clip_actions": 1.0, "mesh_parts": True, "probe": None,
              "families": {"straight": {"success": [False], "reasons": ["checkpoints 0/4"]}}}
    for name in ("normal", "small"):
        folder = tmp_path / name
        folder.mkdir()
        report["probe"] = "object_disk_small" if name == "small" else None
        (folder / "results.json").write_text(json.dumps(report))
        np.savez(folder / "straight_traces.npz", trace=np.zeros((3, 1, 2)), path=paths,
                 contact=np.zeros((3, 1), dtype=bool),
                 object_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1, 1)),
                 success_step=np.array([-1]))
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_object_failures.py"
    cmd = [sys.executable, str(script), "--baseline", str(tmp_path / "normal"),
           "--probe", str(tmp_path / "small")]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["pairs"] == 1
    with np.load(tmp_path / "small" / "straight_traces.npz") as archive:
        changed = dict(archive)
    changed["path"] = paths + 1
    np.savez(tmp_path / "small" / "straight_traces.npz", **changed)
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Paths differ" in result.stderr
