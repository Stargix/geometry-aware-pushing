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
    # 20 % of the tools in one call, at least one: the pilot's 17 of 400 pass, as
    # does a lone retry; a broken controller failing most tools does not.
    assert starts_module.allowed_low(1) == 1
    assert starts_module.allowed_low(400) == 80 > 17
    assert starts_module.allowed_low(1024) == 204


def test_each_simulation_runs_in_a_fresh_process(starts_module, tmp_path):
    args = starts_module.argparse.Namespace(
        panda_xml=Path("panda.xml"),
        count=64,
        seed=3003,
        gap=0.003,
        min_valid=0.25,
        max_worlds=1024,
        device="cuda:0",
        out_dir=tmp_path,
    )
    command = starts_module.child_command(args, [1000, 1001], tmp_path / "low.json")
    assert command[1] == str(SCRIPT)
    tail = command[command.index("--tool-seeds") :]
    assert tail[:3] == ["--tool-seeds", "1000", "1001"]
    assert tail[tail.index("--low-out") + 1] == str(tmp_path / "low.json")
    assert tail[tail.index("--max-worlds") + 1] == "1024"


def test_starts_file_matches_the_name_run_sh_expects(starts_module):
    path = starts_module.starts_file("outputs/contact_starts", 1003, 3003, 64)
    assert path.as_posix() == "outputs/contact_starts/tool1003_mesh_seed3003_n64.pt"
