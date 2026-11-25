"""Check the rank correlation and per-tool averaging of the tool analysis."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_tools.py"


@pytest.fixture
def tools_module():
    spec = importlib.util.spec_from_file_location("analyze_tools", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ranks_share_ties(tools_module):
    assert tools_module.ranks([3.0, 1.0, 3.0, 2.0]).tolist() == [3.5, 1.0, 3.5, 2.0]


def test_spearman_detects_monotone_relations_only(tools_module):
    x = np.arange(12.0)
    rho, p = tools_module.spearman(x, x**3, permutations=2000)
    assert rho == pytest.approx(1.0) and p < 0.01
    rho, p = tools_module.spearman(x, -np.exp(x), permutations=2000)
    assert rho == pytest.approx(-1.0) and p < 0.01
    noise = np.random.default_rng(1).permutation(x)
    rho, p = tools_module.spearman(x, noise, permutations=2000)
    assert abs(rho) < 0.6 and p > 0.05
    assert np.isnan(tools_module.spearman(x, np.ones(12))[0])


def test_per_tool_averages_over_seeds(tools_module):
    shares = {f"share_{o}": 0.0 for o in tools_module.OUTCOMES}
    rows = [
        {"policy": "memory", "tool": 200, "seed": 1, "success": 0.8, **shares},
        {"policy": "memory", "tool": 200, "seed": 2, "success": 0.4, **shares},
        {"policy": "blind", "tool": 200, "seed": 1, "success": 0.1, **shares},
    ]
    table = tools_module.per_tool(rows)
    assert table["memory"][200]["success"] == pytest.approx(0.6)
    assert table["memory"][200]["seeds"] == 2 and table["blind"][200]["seeds"] == 1
