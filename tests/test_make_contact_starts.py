"""Check the batching helpers of scripts/make_contact_starts.py (protocol v5 banks)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_contact_starts.py"


@pytest.fixture
def starts_module():
    pytest.importorskip("mjlab")
    spec = importlib.util.spec_from_file_location("make_contact_starts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batches_fill_the_world_budget_without_splitting_a_tool(starts_module):
    seeds = list(range(1000, 1100))
    groups = starts_module.batches(seeds, per_tool=64, max_worlds=4096)
    assert [len(g) for g in groups] == [64, 36]
    assert sum(groups, []) == seeds
    # A tool larger than the budget still gets its own batch.
    assert starts_module.batches([1, 2], per_tool=8192, max_worlds=4096) == [[1], [2]]


def test_one_awkward_tool_is_allowed_but_not_a_systematic_failure(starts_module):
    # 5 % of the tools in one call, at least one: tool 1008 alone in a batch of 32
    # passes, as does a lone retry; a broken controller failing many tools does not.
    assert starts_module.allowed_low(1) == 1
    assert starts_module.allowed_low(32) == 1
    assert starts_module.allowed_low(1024) == 51


def test_starts_file_matches_the_name_run_sh_expects(starts_module):
    path = starts_module.starts_file("outputs/contact_starts", 1003, 3003, 64)
    assert path.as_posix() == "outputs/contact_starts/tool1003_mesh_seed3003_n64.pt"
