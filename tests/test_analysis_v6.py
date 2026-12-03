"""Check the protocol v6 analyses: hidden-state probing, tool features, point importance."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ridge_r2_is_high_for_a_readable_target_and_near_zero_for_noise():
    hidden = load("analyze_hidden_state")
    rng = np.random.default_rng(0)
    tools = np.repeat(np.arange(40), 8)  # 40 tools, 8 episodes each
    value = rng.normal(size=40)  # one descriptor per tool
    x = rng.normal(size=(len(tools), 16))
    x[:, 3] += 3 * value[tools]  # one unit carries the descriptor
    assert hidden.ridge_cv_r2(x, value[tools], tools, folds=5, alpha=1.0) > 0.8
    noise = rng.normal(size=(len(tools), 16))
    assert hidden.ridge_cv_r2(noise, value[tools], tools, folds=5, alpha=1.0) < 0.1
    with pytest.raises(ValueError):
        hidden.ridge_cv_r2(x[:16], value[tools][:16], tools[:16], folds=5, alpha=1.0)


def test_tree_finds_the_threshold_and_rules_read_in_units():
    features = load("analyze_tool_features")
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 0.1, size=(120, 3))  # e.g. lengths in m
    y = np.where(x[:, 1] > 0.06, 0.8, 0.2) + rng.normal(0, 0.01, 120)
    tree = features.grow_tree(x, y, depth=1, min_leaf=10)
    assert tree["feature"] == 1 and tree["threshold"] == pytest.approx(0.06, abs=0.005)
    rules = features.tree_rules(tree, ("length", "lever_arm", "mass"))
    assert len(rules) == 2 and rules[0].startswith("lever_arm <= 6.") and " cm" in rules[0]
    # A constant target or too few tools gives a single leaf.
    assert "feature" not in features.grow_tree(x, np.ones(120), depth=2, min_leaf=10)
    assert "feature" not in features.grow_tree(x[:15], y[:15], depth=2, min_leaf=10)


def test_regression_recovers_standardized_effects_and_kmeans_separates_groups():
    features = load("analyze_tool_features")
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 2))
    y = 0.3 * standardized(x[:, 0]) + rng.normal(0, 0.05, 300)
    fit = features.regression(x, y, samples=200)
    assert fit["coef"][0] == pytest.approx(0.3, abs=0.02)
    assert fit["low"][1] < 0 < fit["high"][1]  # no effect of the second descriptor
    groups = np.concatenate([rng.normal(0, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2))])
    labels, _ = features.kmeans(groups, k=2)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:])) == 1
    assert labels[0] != labels[-1]


def standardized(v):
    return (v - v.mean()) / v.std()


def test_point_importance_counts_channel_winners_by_region(tmp_path):
    torch = pytest.importorskip("torch")
    importance = load("point_importance")
    from effector_geometry import generate
    from effector_geometry.geometry_encoder import PointNetEncoder

    encoder = PointNetEncoder(in_channels=3).eval()
    cloud = np.random.default_rng(3).normal(size=(64, 3)).astype(np.float32)
    counts = importance.winners(encoder, cloud)
    assert counts.shape == (64,) and counts.sum() == 128  # one winner per pooled channel
    head = np.zeros(64, dtype=bool)
    head[counts.argmax()] = True
    shares = importance.region_shares(counts, head, ~head)
    assert shares["head"]["point_share"] == pytest.approx(1 / 64)
    assert shares["head"]["win_share"] + shares["support"]["win_share"] == pytest.approx(1.0)
    assert shares["head"]["enrichment"] > 1
    # The encoder is read back from a policy checkpoint's actor weights.
    state = {f"encoder.{k}": v for k, v in encoder.state_dict().items()}
    path = tmp_path / "model_999.pt"
    torch.save({"actor_state_dict": state | {"mlp.0.weight": torch.zeros(2, 2)}}, path)
    loaded = importance.encoder_from_checkpoint(path)
    assert np.array_equal(importance.winners(loaded, cloud), counts)
    result = importance.tool_importance(loaded, generate(15), draws=2, seed=0)
    assert set(result) == {"head", "support", "tip", "critical_points"}
    assert 0 < result["critical_points"] <= 64
