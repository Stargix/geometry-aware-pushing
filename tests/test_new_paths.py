"""Protocol v14: the new kinds of path, their scenario files and the analysis.

torch is imported inside the tests, as in the other test modules.
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DT = 0.02


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def pt(torch):
    from effector_geometry import paths

    return paths


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def follow(pt, torch, rows, score_as=None):
    """Push the disk exactly along ``rows``, rest at the end, and score it on ``score_as``."""
    points = pt.path_points(rows)
    lengths = pt.arc_lengths(points)
    arc = torch.linspace(0, 1, 100)[None, :] * lengths[:, -1:]
    trace = pt.point_at(points, lengths, arc).transpose(0, 1)
    if score_as is not None:
        points = pt.path_points(score_as)
        lengths = pt.arc_lengths(points)
    tracker = pt.PathTracker(len(rows))
    for step in range(120):
        position = trace[min(step, 99)]
        tracker.update(position, points, lengths, torch.full((len(rows),), step >= 100), DT)
    return tracker


def test_each_kind_changes_one_thing(pt, torch):
    base = pt.paired_scenarios(128, seed=2002)["families"]
    new = {k: torch.tensor(v) for k, v in pt.new_path_scenarios(128, seed=2002)["families"].items()}
    straight, curve = torch.tensor(base["straight"]), torch.tensor(base["curve"])
    assert list(new) == list(pt.NEW_PATHS)
    for rows in new.values():
        assert rows.shape == (128, 6)
        assert torch.equal(rows[:, :2], curve[:, :2])  # the same start positions
    one = torch.ones(128)
    for kind, reference, same, bends in (
        ("turned_45", straight, [3, 4], one), ("turned_90", straight, [3, 4], one),
        ("long_straight", straight, [2, 4], one), ("long_curve", curve, [2, 4], one),
        ("sharp_curve", curve, [2, 3], one), ("s_curve", new["long_curve"], [2, 3], 2 * one),
    ):  # fmt: skip
        assert torch.equal(new[kind][:, same], reference[:, same]), kind
        assert torch.equal(new[kind][:, 5], bends), kind
    for angle in (45, 90):
        turn = new[f"turned_{angle}"][:, 2]
        assert torch.allclose(turn.abs(), torch.full((128,), math.radians(angle)))
        assert 40 < (turn > 0).sum() < 88  # both sides
    for kind, low, high in (("long_straight", 0.18, 0.22), ("sharp_curve", 0.12, 0.16)):
        span = new[kind][:, 3]
        assert span.min() >= low - 1e-6 and span.max() <= high + 1e-6
    for kind, low, high in (("sharp_curve", 0.055, 0.065), ("s_curve", 0.030, 0.035)):
        size = new[kind][:, 4].abs()
        assert size.min() >= low - 1e-6 and size.max() <= high + 1e-6
        assert torch.equal(torch.sign(new[kind][:, 4]), torch.sign(curve[:, 4]))


def test_a_sixth_value_makes_an_s_curve_and_old_rows_stay_the_same(pt, torch):
    rows = torch.tensor([[0.5, 0.0, 0.0, 0.2, 0.03]])
    one, two = (torch.cat((rows, torch.tensor([[bends]])), dim=1) for bends in (1.0, 2.0))
    assert torch.equal(pt.path_points(rows), pt.path_points(one))
    points = pt.path_points(two)[0]
    assert points[16, 1] == pytest.approx(0.03) and points[48, 1] == pytest.approx(-0.03)
    assert abs(float(points[32, 1])) < 1e-6 and abs(float(points[64, 1])) < 1e-6


def test_every_kind_can_succeed_and_a_wrong_push_fails(pt, torch):
    families = pt.new_path_scenarios(32, seed=2002)["families"]
    for kind, values in families.items():
        rows = torch.tensor(values)
        assert follow(pt, torch, rows).succeeded.all(), kind
        wrong = rows.clone()
        if pt.NEW_PATHS[kind].straight:
            wrong[:, 2] = math.pi / 6 if kind.startswith("long") else 0.0  # another direction
        else:
            wrong[:, 4] = 0.0  # straight to the same end
        assert not follow(pt, torch, wrong, score_as=rows).succeeded.any(), kind


def test_scenario_files_hold_either_the_protocol_or_the_new_paths(pt, torch, tmp_path):
    env = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    out = tmp_path / "new.json"
    command = [sys.executable, str(ROOT / "scripts" / "make_path_scenarios.py"), "--seed", "2002",
               "--count", "8", "--new-paths", "--out", str(out)]  # fmt: skip
    subprocess.run(command, check=True, env=env, capture_output=True)
    assert pt.load_scenarios(out)["families"] == pt.new_path_scenarios(8, 2002)["families"]
    broken = json.loads(out.read_text())
    del broken["families"]["s_curve"]
    out.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="families"):
        pt.load_scenarios(out)


def test_new_paths_run_in_the_environment(pt, torch):
    xml = os.environ.get("PANDA_XML")
    if not xml:
        pytest.skip("Set PANDA_XML to the Menagerie panda_nohand.xml")
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.pushing_task import pushing_cfg

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rows = pt.new_path_scenarios(2, seed=2002)["families"]["s_curve"]
    cfg = pushing_cfg(Path(xml), 15, 2, task="path", scenarios=rows)
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    command = env.command_manager.get_term("goal")
    expected = pt.path_points(torch.tensor(rows, device=device))
    points = command.points - env.scene.env_origins[:, None, :2]
    assert torch.allclose(points, expected, atol=1e-5)
    assert torch.allclose(command.target_pos[:, :2], command.points[:, -1])
    env.step(torch.zeros(2, 6, device=device))
    env.close()


def write_evaluations(root, success):
    """Evaluation folders of the protocol v14 policy; ``success`` per kind (of 100 episodes)."""
    from effector_geometry.paths import FAMILIES, NEW_PATHS
    from effector_geometry.protocol import NEW_PATH_ARM, NEW_PATH_EVAL_TOOLS, NEW_PATH_SEEDS

    def family(wins, shift):
        wins += shift
        return {"success": [i < wins for i in range(100)],
                "reasons": ["success"] * wins + ["cross-track 3.1 cm"] * (100 - wins)}  # fmt: skip

    for seed in NEW_PATH_SEEDS:
        run = f"2026-12-05_10-00-00_{NEW_PATH_ARM}_abc123abc123_seed{seed}"
        for tool in NEW_PATH_EVAL_TOOLS:
            shift = seed - 2 + tool % 3 - 1
            for scenarios, kinds in (("path_eval", FAMILIES), ("new_paths", tuple(NEW_PATHS))):
                for probe in (None, "object_light") if scenarios == "path_eval" else (None,):
                    name = f"{scenarios}_seed2002_n128"
                    out = root / (f"{run}_model_999_tool{tool}_{name}"
                                  f"{f'_probe-{probe}' if probe else ''}_20261209-100000")  # fmt: skip
                    out.mkdir(parents=True)
                    wins = {k: 5 if probe else success[k] for k in kinds}
                    (out / "results.json").write_text(json.dumps({
                        "checkpoint": f"outputs/runs/{run}/model_999.pt", "probe": probe,
                        "scenarios": f"outputs/scenarios/{name}.json", "tool_seed": tool,
                        "mesh_parts": True,
                        "families": {k: family(w, shift) for k, w in wins.items()}}))  # fmt: skip


def test_the_analysis_finds_the_weaknesses(torch, tmp_path, capsys):
    analysis = load("analyze_new_paths")
    success = {"straight": 90, "curve": 88, "turned_45": 87, "turned_90": 40, "long_straight": 91,
               "long_curve": 70, "sharp_curve": 80, "s_curve": 66}  # fmt: skip
    write_evaluations(tmp_path / "eval", success)
    folders = [str(p) for p in (tmp_path / "eval").iterdir()]
    sys.argv = ["analyze_new_paths.py", *folders, "--out", str(tmp_path / "out.json")]
    analysis.main()
    report = json.loads((tmp_path / "out.json").read_text())
    kinds = report["kinds"]
    assert kinds["straight"]["success"]["mean"] == pytest.approx(0.90, abs=0.005)  # no probes
    assert kinds["turned_90"]["change"]["difference"] == pytest.approx(-0.50)
    assert kinds["s_curve"]["reference"] == "long_curve"  # not the protocol curve
    assert kinds["s_curve"]["change"]["difference"] == pytest.approx(-0.04)
    assert kinds["turned_90"]["reasons"]["off the path"] == pytest.approx(0.60, abs=0.005)
    # sharp_curve loses 8 points: clearly worse, but below the 10 fixed in the protocol.
    assert report["weaknesses"] == ["turned_90", "long_curve"]
    assert "worth its own version: yes" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # never overwrites a result
        analysis.main()
    incomplete = [f for f in folders if "seed2_model_999_tool200_new_paths" not in f]
    assert len(incomplete) == len(folders) - 1
    sys.argv = ["analyze_new_paths.py", *incomplete, "--out", str(tmp_path / "other.json")]
    with pytest.raises(SystemExit):  # a missing evaluation is an error
        analysis.main()


def test_a_loss_that_only_some_tools_share_is_uncertain(torch):
    import numpy as np

    analysis = load("analyze_new_paths")
    reference = np.full((4, 3), 0.9)
    new = reference.copy()
    new[0] = 0.4
    d = analysis.paired_change(new, reference)
    assert d["difference"] == pytest.approx(-0.125) and not d["excludes_zero"]
    assert analysis.paired_change(reference - 0.2, reference)["excludes_zero"]
