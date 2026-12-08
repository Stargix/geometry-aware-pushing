"""Protocol v16: training on varied paths, its contact starts and the analysis.

torch is imported inside the tests, as in the other test modules.
"""

import importlib.util
import json
import math
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def pt(torch):
    from effector_geometry import paths

    return paths


@pytest.fixture
def xml():
    path = os.environ.get("PANDA_XML")
    if not path:
        pytest.skip("Set PANDA_XML to the Menagerie panda_nohand.xml")
    return Path(path)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(pt, torch, count, cfg, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return pt.sample_paths(
        count, cfg.ranges, cfg.curve_probability, generator, curve_ranges=cfg.curve_ranges
    )


def inside(rows, ranges, offset=True):
    """Which rows lie inside ``ranges``, for curves (``offset``) or straight paths."""
    ok = rows[:, 4].abs() < 1e-9 if not offset else True
    checks = [(rows[:, 0], ranges.start_x), (rows[:, 1], ranges.start_y),
              (rows[:, 2], ranges.heading), (rows[:, 3], ranges.span)]  # fmt: skip
    if offset:
        checks.append((rows[:, 4].abs(), ranges.offset))
    for values, (low, high) in checks:
        ok = ok & (values >= low - 1e-6) & (values <= high + 1e-6)
    return ok


def test_varied_paths_fill_their_ranges(pt, torch):
    cfg = pt.VARIED_PATHS
    rows = sample(pt, torch, 20000, cfg)
    assert rows.shape == (20000, 5)
    curved = rows[:, 4] != 0
    assert 0.48 < curved.float().mean() < 0.52
    straight, curves = rows[~curved], rows[curved]
    assert (
        inside(straight, cfg.ranges, offset=False).all() and inside(curves, cfg.curve_ranges).all()
    )
    assert straight[:, 2].min() < -1.5 and straight[:, 2].max() > 1.5  # both sides, to 90 degrees
    assert 0.7 < curves[:, 2].max() <= math.pi / 4 + 1e-6
    assert curves[:, 4].min() < -0.06 and curves[:, 4].max() > 0.06  # bends either way
    assert rows[:, 3].min() < 0.125 and rows[:, 3].max() > 0.215


def test_the_protocol_sampler_is_unchanged(pt, torch):
    # Two ranges cost extra draws, so the protocol's own sampling must not take that branch.
    cfg = pt.PathTaskCfg()
    assert cfg.curve_ranges is None
    expected = pt.sample_bases(64, cfg.ranges, torch.Generator().manual_seed(5))
    rows = sample(pt, torch, 64, cfg, seed=5)
    assert torch.equal(rows[:, :4], expected[:, :4])
    assert torch.equal(rows[:, 4][rows[:, 4] != 0], expected[:, 4][rows[:, 4] != 0])


def test_the_trained_kinds_lie_inside_the_training_ranges_and_s_curves_do_not(pt, torch):
    from effector_geometry.protocol import VARIED_PATH_SETS

    families = pt.new_path_scenarios(128, seed=2002)["families"]
    families |= pt.paired_scenarios(128, seed=2002)["families"]
    cfg = pt.VARIED_PATHS
    for kind in VARIED_PATH_SETS["trained kinds"] + VARIED_PATH_SETS["protocol paths"]:
        rows = torch.tensor(families[kind])
        curved = bool((rows[:, 4] != 0).any())
        ranges = cfg.curve_ranges if curved else cfg.ranges
        assert inside(rows, ranges, offset=curved).all(), kind
    assert (torch.tensor(families["s_curve"])[:, 5] == 2).all()  # training has one bend
    assert set(families) == {k for members in VARIED_PATH_SETS.values() for k in members}


def test_the_arms_differ_in_one_training_option_each():
    from effector_geometry.policies import policy_from_run_name
    from effector_geometry.protocol import BOTH_ARMS, VARIED_PATH_ARMS

    paths, both, base = VARIED_PATH_ARMS.values()
    assert paths.replace("_vp_", "_") == base == both.replace("_vo_vp_", "_")
    assert BOTH_ARMS["varied, memory"] == both.replace("_vp_", "_")
    curves, failures = load("plot_training_curves"), load("failure_breakdown")
    run = "2026-12-09_{}_abc123abc123_seed1"
    labels = [curves.arm_of(run.format(s)) for s in (base, paths, both)]
    assert [label.split("critic+curriculum")[1] for label in labels] == [
        "", "+varied paths", "+varied objects+varied paths"]  # fmt: skip
    assert failures.step4_variant(run.format(both)).endswith("varied objects+varied paths")
    for setting in (base, paths, both):
        assert policy_from_run_name(run.format(setting)) == "lstm_pointnet64_xyz"


def test_contact_starts_are_recorded_for_the_same_paths_as_training(pt, torch, xml, tmp_path):
    pytest.importorskip("mjlab")
    from effector_geometry.contact_starts import save_contact_starts
    from effector_geometry.protocol import protocol_tool
    from effector_geometry.pushing_task import pushing_cfg, training_path_cfg

    assert training_path_cfg("limit", vary_paths=True) is pt.VARIED_PATHS
    with pytest.raises(ValueError, match="limit4"):
        training_path_cfg("limit4", vary_paths=True)
    tool, files = protocol_tool(15), {}
    for varied in (False, True):
        files[varied] = tmp_path / f"{varied}.pt"
        info = {"vary_paths": True} if varied else {}  # files from before v16 say nothing
        save_contact_starts(files[varied], torch.zeros(1, 5), torch.zeros(1, 7), torch.zeros(1, 7),
                            tool.digest, info)  # fmt: skip
    for varied in (False, True):
        cfg = pushing_cfg(xml, 15, 2, task="path", contact_starts=files[varied], vary_paths=varied)
        assert (cfg.commands["goal"].path == pt.VARIED_PATHS) == varied
        with pytest.raises(ValueError, match="recorded for"):
            pushing_cfg(xml, 15, 2, task="path", contact_starts=files[varied],
                        vary_paths=not varied)  # fmt: skip
    rows = pt.paired_scenarios(2, seed=2002)["families"]["curve"]
    with pytest.raises(ValueError, match="vary_paths"):
        pushing_cfg(xml, 15, 2, task="path", scenarios=rows, vary_paths=True)


def test_the_recorder_samples_the_paths_it_is_asked_for(pt, torch):
    pytest.importorskip("mjlab")
    starts = load("make_contact_starts")
    args = Namespace(count=256, vary_paths=True)
    varied = starts.training_paths(args, 7)
    assert varied[:, 3].max() > 0.2 and varied[:, 2].abs().max() > 1.0
    args.vary_paths = False
    protocol = starts.training_paths(args, 7)
    assert torch.equal(protocol, sample(pt, torch, 256, pt.PathTaskCfg(), seed=7))


def test_varied_paths_run_in_the_environment(pt, torch, xml):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.object_variation import ObjectRanges
    from effector_geometry.protocol import protocol_tool
    from effector_geometry.pushing_task import pushing_cfg

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = pushing_cfg(xml, 15, 64, tools=[protocol_tool(s) for s in (15, 3)], task="path",
                      path_reward="limit", privileged_critic=True, tolerance_curriculum=True,
                      object_ranges=ObjectRanges(), vary_paths=True)  # fmt: skip
    cfg.seed = 1
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    rows = env.command_manager.get_term("goal").params
    assert rows.shape == (64, 5)
    assert rows[:, 2].abs().max() > 0.8 and rows[:, 3].max() > 0.18
    obs = env.step(torch.zeros(64, 6, device=device))[0]
    assert all(torch.isfinite(v).all() for v in obs.values())
    env.close()


def write_evaluations(root, success):
    """Evaluation folders of every v16 arm; ``success[arm]`` per kind (of 100 episodes)."""
    from effector_geometry.paths import FAMILIES, NEW_PATHS
    from effector_geometry.protocol import (
        VARIED_PATH_ARMS,
        VARIED_PATH_EVAL_TOOLS,
        VARIED_PATH_SEEDS,
    )

    def family(wins):
        return {"success": [i < wins for i in range(100)],
                "reasons": ["success"] * wins + ["checkpoints 1/4"] * (100 - wins)}  # fmt: skip

    for arm, setting in VARIED_PATH_ARMS.items():
        for seed in VARIED_PATH_SEEDS:
            run = f"2026-12-09_10-00-00_{setting}_abc123abc123_seed{seed}"
            for tool in VARIED_PATH_EVAL_TOOLS:
                shift = seed - 2 + tool % 3 - 1
                for name, kinds in (("path_eval", FAMILIES), ("new_paths", tuple(NEW_PATHS))):
                    name += "_seed2002_n128"
                    out = root / f"{run}_model_999_tool{tool}_{name}_20261209-100000"
                    out.mkdir(parents=True)
                    (out / "results.json").write_text(json.dumps({
                        "checkpoint": f"outputs/runs/{run}/model_999.pt", "probe": None,
                        "scenarios": f"outputs/scenarios/{name}.json", "tool_seed": tool,
                        "mesh_parts": True,
                        "families": {k: family(success[arm][k] + shift) for k in kinds}}))  # fmt: skip


def test_the_analysis_answers_the_fixed_questions(torch, tmp_path, capsys):
    analysis = load("analyze_varied_paths")
    kinds = ("straight", "curve", "turned_45", "turned_90", "long_straight", "long_curve",
             "sharp_curve", "s_curve")  # fmt: skip
    success = {
        "one path family": dict(zip(kinds, (89, 89, 56, 5, 84, 78, 80, 85), strict=True)),
        "varied paths": dict(zip(kinds, (84, 84, 80, 70, 84, 82, 80, 85), strict=True)),
        "varied disks and paths": dict(zip(kinds, (84, 84, 80, 75, 84, 82, 80, 85), strict=True)),
    }
    write_evaluations(tmp_path / "eval", success)
    folders = [str(p) for p in (tmp_path / "eval").iterdir()]
    sys.argv = ["analyze_varied_paths.py", *folders, "--out", str(tmp_path / "out.json")]
    analysis.main()
    report = json.loads((tmp_path / "out.json").read_text())
    gain = report["differences"]["varied paths"]
    assert gain["trained kinds"]["difference"] == pytest.approx((24 + 65 + 0 + 4 + 0) / 500)
    assert gain["protocol paths"]["difference"] == pytest.approx(-0.05)
    assert report["read_outs"] == {
        "varied paths help on the trained kinds": True,
        "varied paths carry over to S-curves": False,
        "varied paths cost on the protocol paths": True,
        "adding varied disks costs on the trained kinds": False,
    }
    assert set(report["weaknesses"]["one path family"]) == {"turned_45", "turned_90", "long_curve"}
    assert set(report["weaknesses"]["varied paths"]) == {"turned_90"}
    assert report["weaknesses"]["varied disks and paths"] == {}
    assert "Fixed read-outs" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # never overwrites a result
        analysis.main()
    incomplete = [f for f in folders if "_vo_vp_" not in f or "seed2_model_999_tool200" not in f]
    assert len(incomplete) == len(folders) - 2
    sys.argv = ["analyze_varied_paths.py", *incomplete, "--out", str(tmp_path / "other.json")]
    with pytest.raises(SystemExit):  # a missing evaluation is an error
        analysis.main()
