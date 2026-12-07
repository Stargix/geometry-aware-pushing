"""Check protocol v12: 48 new tools unlike the training ones, for evaluation only."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from effector_geometry.mjcf import tool_xml
from effector_geometry.novel_tools import EVERYDAY
from effector_geometry.protocol import (
    NOVEL_ARMS,
    NOVEL_EVAL_TOOLS,
    NOVEL_GROUPS,
    NOVEL_SEEDS,
    NOVEL_TOOLS,
    SCALING_BANK,
    SCALING_STRETCH_BANK,
    SCALING_TEST_TOOLS,
    check_training_tools,
    protocol_tool,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_the_groups_hold_48_distinct_unused_tools():
    assert {g: len(t) for g, t in NOVEL_GROUPS.items()} == {
        "Control": 8, "New heads": 16, "New structure": 12, "Everyday tools": 12}  # fmt: skip
    assert len(set(NOVEL_EVAL_TOOLS)) == 48
    used = {*SCALING_BANK, *SCALING_STRETCH_BANK, *SCALING_TEST_TOOLS}
    assert not used & set(NOVEL_EVAL_TOOLS)
    assert len(NOVEL_TOOLS["everyday"]) == len(EVERYDAY)


@pytest.mark.parametrize("seed", NOVEL_EVAL_TOOLS)
def test_each_tool_is_repeatable_and_compiles(seed):
    tool = protocol_tool(seed)
    assert tool.seed == seed
    assert tool.digest == protocol_tool(seed).digest
    model = mujoco.MjModel.from_xml_string(tool_xml(tool))
    assert 0.0 < model.body_mass.sum() < 2.0


@pytest.mark.parametrize("seed", [7000, 7100, 7500, 7811, 7899])
def test_new_tools_are_refused_for_training(seed):
    with pytest.raises(ValueError):
        check_training_tools([100, seed])


def synthetic_summary(success):
    """A summary in which ``success(arm, tool, seed)`` is every arm's success."""
    groups = {}
    for arm, setting in NOVEL_ARMS.items():
        for tool in NOVEL_EVAL_TOOLS:
            values = [success(arm, tool, seed) for seed in NOVEL_SEEDS]
            family = {"success_per_seed": values}
            groups[f"{setting}_0123abcd model_999 on tool{tool}"] = {
                "seeds": list(NOVEL_SEEDS), "straight": family, "curve": family}  # fmt: skip
    return {"groups": groups}


def test_the_analysis_finds_a_planted_drop_and_gain(tmp_path, monkeypatch, capsys):
    import analyze_novel_tools

    heads = set(NOVEL_GROUPS["New heads"])

    def success(arm, tool, seed):
        return 0.8 - 0.3 * (tool in heads) + 0.1 * (arm == "v10 best") + 0.001 * seed

    summary, novelty, out = (tmp_path / f"{n}.json" for n in ("summary", "novelty", "out"))
    summary.write_text(json.dumps(synthetic_summary(success)))
    novelty.write_text(json.dumps({t: i for i, t in enumerate(NOVEL_EVAL_TOOLS)}))
    argv = ["analyze_novel_tools.py", str(summary), "--novelty", str(novelty), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    analyze_novel_tools.main()
    report = json.loads(out.read_text())
    for arm in NOVEL_ARMS:
        drop = report["drop"][arm]
        assert drop["New heads"]["difference"] == pytest.approx(-0.3)
        assert drop["New heads"]["high"] < 0
        assert not drop["Everyday tools"]["excludes_zero"]
    planned = report["comparison"]["all 40 new tools"]
    assert planned["seeds"]["difference"] == pytest.approx(0.1)
    assert planned["seeds"]["low"] > 0 and planned["seeds_and_tools"]["low"] > 0
    assert "<- planned" in capsys.readouterr().out


def test_a_missing_evaluation_is_an_error():
    from analyze_novel_tools import tables

    groups = synthetic_summary(lambda *_: 0.5)["groups"]
    table = tables(groups, NOVEL_ARMS, NOVEL_EVAL_TOOLS, NOVEL_SEEDS)
    assert all(np.allclose(t, 0.5) and t.shape == (48, 3) for t in table.values())
    del groups[next(iter(groups))]
    with pytest.raises(ValueError, match="missing"):
        tables(groups, NOVEL_ARMS, NOVEL_EVAL_TOOLS, NOVEL_SEEDS)


def test_video_panels_take_their_own_tool_and_probe():
    pytest.importorskip("mjlab.envs", exc_type=Exception)
    from render_rollouts import grid, parse_panel

    assert parse_panel("a=run/model.pt@tool=7100@probe=object_slippery", 200) == (
        "a", Path("run/model.pt"), 7100, "object_slippery")  # fmt: skip
    assert parse_panel("b=random", 200) == ("b", None, 200, None)
    for bad in ("a=x.pt", "a=x.pt@tool=1@probe=nonsense"):
        with pytest.raises(ValueError):
            parse_panel(bad, None)
    assert grid([np.zeros((4, 5, 3), np.uint8)] * 5, 4).shape == (8, 20, 3)
