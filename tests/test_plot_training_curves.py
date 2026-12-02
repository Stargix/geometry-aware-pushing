"""Check that training curves are read from RSL-RL console logs per run."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_training_curves.py"

LOG = """\
                       Run name: path_limit_cs0.5_lstm_ent0.002_tools16_abc_seed1
                    Learning iteration 0/2
              Metrics/goal/path_success: 0.1000
                    Learning iteration 1/2
              Metrics/goal/path_success: 0.2500
                       Run name: path_limit_cs0.5_geo_ent0.002_tools16_abc_seed1
                    Learning iteration 0/2
              Metrics/goal/path_success: 0.5000
"""


@pytest.fixture
def curves_module():
    spec = importlib.util.spec_from_file_location("plot_training_curves", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_curves_per_run_and_policy(curves_module, tmp_path):
    log = tmp_path / "train.log"
    log.write_text(LOG)
    curves = curves_module.read_logs([log], "Metrics/goal/path_success")
    memory = curves["path_limit_cs0.5_lstm_ent0.002_tools16_abc_seed1"]
    assert memory == {0: 0.1, 1: 0.25}
    assert curves["path_limit_cs0.5_geo_ent0.002_tools16_abc_seed1"] == {0: 0.5}
    assert [curves_module.policy_of(run) for run in curves] == ["memory", "geometry"]
    only = curves_module.read_logs([log], "Metrics/goal/path_success", pattern="_geo_")
    assert list(only) == ["path_limit_cs0.5_geo_ent0.002_tools16_abc_seed1"]
