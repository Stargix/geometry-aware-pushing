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


def test_posture_probe_changes_are_paired_by_seed_and_tool():
    posture = load("analyze_posture_probe")

    def entry(seeds, s, c):
        return {"seeds": seeds, "straight": {"success_per_seed": s},
                "curve": {"success_per_seed": c}}  # fmt: skip

    mem = "path_limit_cs0.5_lstm_ent0.002_tools256_abc"
    px = "path_limit_cs0.5_geo_pointnet64_xyz_ent0.002_tools256_abc"
    groups = {
        f"{mem} model_999 on tool200": entry([1, 2], [0.8, 0.6], [0.8, 0.6]),
        f"{mem} model_999 probe-start_shared on tool200": entry([1, 2], [0.4, 0.4], [0.4, 0.4]),
        f"{mem} model_999 on tool201": entry([1, 2], [1.0, 1.0], [1.0, 1.0]),  # never probed
        f"{px} model_999 on tool200": entry([1], [0.5], [0.7]),
        f"{px} model_999 probe-start_shared on tool200": entry([1], [0.6], [0.6]),
        f"stretch_{mem} model_999 probe-start_shared on tool200": entry([1], [0.0], [0.0]),
        f"{mem} model_999 on held-out tools": entry([1], [0.5], [0.5]),
    }
    data = posture.changes(groups)
    assert set(data) == {"memory", "pointnet64_xyz"}  # the stretched run is left out
    assert data["memory"][200] == {1: (0.8, 0.4), 2: (0.6, 0.4)}
    assert data["memory"][201] == {}  # no probe: nothing to pair
    assert data["pointnet64_xyz"][200] == {1: (pytest.approx(0.6), 0.6)}
    seeds, normal, probed = posture.subset_change(data["memory"], [200, 201, 999])
    assert seeds == [1, 2] and normal.tolist() == [0.8, 0.6] and probed.tolist() == [0.4, 0.4]
    assert posture.policy_of("path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools16_x") is None


def test_posture_probe_report_compares_with_the_control(tmp_path, monkeypatch, capsys):
    import json

    posture = load("analyze_posture_probe")
    tools = (200, 201, 202, 203, 300, 301)
    extra = dict(zip(tools, (0.10, 0.10, 0.08, 0.05, 0.02, 0.0)))  # m above each tool's own start
    groups = {}
    for frag in ("geo_lstm_pointnet64_xyz", "geo_pointnet64_xyz", "lstm"):
        setting = f"path_limit_cs0.5_{frag}_ent0.002_tools256_abc"
        for t in tools:
            # The control loses a fixed 5 points; the memory arm also loses with the extra lift.
            loss = 0.05 + (2.0 * extra[t] if frag == "lstm" else 0.0)
            normal = [0.8, 0.7, 0.75]
            entry = {"seeds": [1, 2, 3], "straight": {"success_per_seed": normal},
                     "curve": {"success_per_seed": normal}}  # fmt: skip
            probed = [v - loss for v in normal]
            groups[f"{setting} model_999 on tool{t}"] = entry
            groups[f"{setting} model_999 probe-start_shared on tool{t}"] = {
                **entry, "straight": {"success_per_seed": probed},
                "curve": {"success_per_seed": probed}}  # fmt: skip
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"groups": groups, "tool_sets": {}}))
    shared = tmp_path / "shared.json"
    shared.write_text(json.dumps({
        "lift_m": 0.10, "training_max_lift_m": 0.07, "own_start_raised": [202, 203, 300, 301],
        "tools": [{"seed": t, "extra_lift_m": e} for t, e in extra.items()]}))  # fmt: skip
    out = tmp_path / "posture.json"
    argv = ["x", str(summary), "--posture", str(shared), "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    posture.main()
    report = json.loads(out.read_text())
    assert report["subsets"]["own start standard"] == [200, 201]
    control = report["changes"]["pointnet64_xyz"]["all test tools"]["difference"]
    assert control == pytest.approx(-0.05)
    beyond = report["vs_control"]["memory"]
    assert beyond["own start standard"]["difference"] == pytest.approx(-0.20)
    assert beyond["own start raised"]["difference"] == pytest.approx(-0.075)  # misled less
    both = report["vs_control"]["memory_pointnet"]["all test tools"]
    assert both["difference"] == pytest.approx(0.0)
    assert report["extra_lift"]["memory"]["rho"] == pytest.approx(-1.0)
    assert "training tools: at most 7.0 cm" in capsys.readouterr().out


def test_in_range_posture_probe_is_read_from_the_posture_json(tmp_path, monkeypatch, capsys):
    import json

    posture = load("analyze_posture_probe")
    entry = {"seeds": [1, 2], "straight": {"success_per_seed": [0.8, 0.6]},
             "curve": {"success_per_seed": [0.8, 0.6]}}  # fmt: skip
    low = {**entry, "straight": {"success_per_seed": [0.5, 0.5]},
           "curve": {"success_per_seed": [0.5, 0.5]}}  # fmt: skip
    groups = {}
    for frag in ("geo_pointnet64_xyz", "lstm"):
        setting = f"path_limit_cs0.5_{frag}_ent0.002_tools256_abc"
        for t in (200, 202):  # 201 is excluded: evaluated normally only
            groups[f"{setting} model_999 on tool{t}"] = entry
            groups[f"{setting} model_999 probe-start_shared_in_range on tool{t}"] = low
            groups[f"{setting} model_999 probe-start_shared on tool{t}"] = entry  # v7: ignored
        groups[f"{setting} model_999 on tool201"] = entry
    data = posture.changes(groups, "start_shared_in_range")
    assert data["memory"][200] == {1: (0.8, 0.5), 2: (0.6, 0.5)}
    assert data["memory"][201] == {}
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"groups": groups, "tool_sets": {}}))
    shared = tmp_path / "shared.json"
    shared.write_text(json.dumps({
        "probe": "start_shared_in_range", "lift_m": 0.05, "training_max_lift_m": 0.07,
        "own_start_raised": [202], "excluded": [201],
        "tools": [{"seed": 200, "extra_lift_m": 0.05}, {"seed": 202, "extra_lift_m": 0.01}]}))  # fmt: skip
    out = tmp_path / "posture.json"
    monkeypatch.setattr("sys.argv", ["x", str(summary), "--posture", str(shared), "--out", str(out)])
    posture.main()
    report = json.loads(out.read_text())
    assert report["probe"] == "start_shared_in_range" and report["excluded"] == [201]
    assert report["subsets"]["all test tools"] == [200, 202]
    assert report["changes"]["memory"]["all test tools"]["difference"] == pytest.approx(-0.2)
    assert "Not evaluated (need a higher start than start_shared_in_range allows): [201]" in (
        capsys.readouterr().out
    )
