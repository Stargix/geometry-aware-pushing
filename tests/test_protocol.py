"""Check the evaluation protocol's tool splits and its guard against leakage."""

import pytest

from effector_geometry.model import TRAIN_SHAPES, UNSEEN_SHAPES
from effector_geometry.protocol import (
    HELD_OUT_TOOLS,
    TRAINING_TOOLS,
    UNSEEN_FAMILY_TOOLS,
    check_training_tools,
    protocol_tool,
)


def test_training_and_held_out_tools_are_disjoint():
    assert len(TRAINING_TOOLS) == 16 and len(HELD_OUT_TOOLS) == 8
    assert len(UNSEEN_FAMILY_TOOLS) == 8
    assert not set(TRAINING_TOOLS) & set(HELD_OUT_TOOLS)
    assert not set(TRAINING_TOOLS) & set(UNSEEN_FAMILY_TOOLS)
    assert not set(HELD_OUT_TOOLS) & set(UNSEEN_FAMILY_TOOLS)


def test_held_out_and_unseen_tools_are_refused_for_training():
    check_training_tools(TRAINING_TOOLS)
    check_training_tools([15])
    with pytest.raises(ValueError, match=r"\[200\]"):
        check_training_tools([100, 200])
    with pytest.raises(ValueError, match=r"\[300\]"):
        check_training_tools([100, 300])


def test_protocol_tool_builds_unseen_families_without_changing_seen_seeds():
    from effector_geometry import generate

    assert protocol_tool(100).digest == generate(100).digest
    assert protocol_tool(200).digest == generate(200).digest
    unseen_heads = {protocol_tool(seed).topology.split(":")[-1] for seed in UNSEEN_FAMILY_TOOLS}
    assert unseen_heads == set(UNSEEN_SHAPES)
    assert not (unseen_heads & set(TRAIN_SHAPES))


def test_extrapolation_tools_are_the_held_out_tools_outside_the_training_range():
    from effector_geometry import generate
    from effector_geometry.descriptors import tool_descriptors
    from effector_geometry.protocol import EXTRAPOLATION_TOOLS

    training = [tool_descriptors(generate(seed)) for seed in TRAINING_TOOLS]
    numeric = ("length", "lever_arm", "tip_offset", "tip_width", "mass", "parts", "bends")
    outside = set()
    for seed in HELD_OUT_TOOLS:
        d = tool_descriptors(generate(seed))
        for key in numeric:
            values = [t[key] for t in training]
            if not min(values) <= d[key] <= max(values):
                outside.add(seed)
        if d["head"] not in {t["head"] for t in training}:
            outside.add(seed)
    assert outside == set(EXTRAPOLATION_TOOLS)


def test_training_size_splits_evenly_over_the_training_tools():
    from effector_geometry.protocol import TRAINING_ENVS, TRAINING_ITERATIONS

    assert TRAINING_ENVS % len(TRAINING_TOOLS) == 0 and TRAINING_ITERATIONS > 0


def test_policy_arms_and_comparisons_are_consistent():
    from effector_geometry.policies import POLICIES
    from effector_geometry.protocol import COMPARISONS, POLICY_ARMS

    assert all(policy in POLICIES for policy, _ in POLICY_ARMS.values())
    assert len(set(POLICY_ARMS.values())) == len(POLICY_ARMS)
    assert all(a in POLICY_ARMS and b in POLICY_ARMS for a, b in COMPARISONS)


def test_each_ablation_comparison_changes_one_setting():
    from effector_geometry.geometry_encoder import POINT_CLOUD_LAYOUTS
    from effector_geometry.policies import POLICIES
    from effector_geometry.protocol import ABLATION_ARMS, ABLATION_COMPARISONS

    assert all(policy in POLICIES for policy, _, _ in ABLATION_ARMS.values())
    # PointNet arms always train on resampled points (train_pushing.py).
    assert all(aug for policy, _, aug in ABLATION_ARMS.values() if policy in POINT_CLOUD_LAYOUTS)

    def settings(arm):
        policy, _, aug = ABLATION_ARMS[arm]
        points, channels = POINT_CLOUD_LAYOUTS.get(policy, (64, 3))
        encoder = "pointnet" if policy in POINT_CLOUD_LAYOUTS else "mlp"
        return {"encoder": encoder, "points": points, "normals": channels == 6, "aug": aug}

    for a, b in ABLATION_COMPARISONS:
        changed = [k for k, v in settings(a).items() if settings(b)[k] != v]
        assert len(changed) == 1, (a, b, changed)


def test_follow_up_arms_and_comparisons_are_consistent():
    from effector_geometry.policies import (
        POLICIES,
        RMA_POLICIES,
        RMA_TEACHERS,
        geometry_mode_for_policy,
    )
    from effector_geometry.protocol import FOLLOW_UP_ARMS, FOLLOW_UP_COMPARISONS

    for policy, geometry_obs, teacher in FOLLOW_UP_ARMS.values():
        assert policy in POLICIES
        geometry_mode_for_policy(policy, geometry_obs)  # a valid combination
        # Exactly the RMA students name a teacher, and only a feed-forward PointNet one.
        assert (teacher is not None) == (policy in RMA_POLICIES)
        assert teacher is None or teacher in RMA_TEACHERS
    assert len(set(FOLLOW_UP_ARMS.values())) == len(FOLLOW_UP_ARMS)
    assert all(a in FOLLOW_UP_ARMS and b in FOLLOW_UP_ARMS for a, b in FOLLOW_UP_COMPARISONS)
    # The new teacher is the ablation's best arm, and the new policy observes its cloud.
    assert FOLLOW_UP_ARMS["rma_xyz"][2] == FOLLOW_UP_ARMS["pointnet64_xyz"][0]
    assert geometry_mode_for_policy("lstm_pointnet64_xyz", True) == "pointnet64_xyz"


def test_confirmation_tools_are_new_and_refused_for_training():
    from effector_geometry.protocol import CONFIRMATION_TOOL_SETS

    sets = [TRAINING_TOOLS, HELD_OUT_TOOLS, UNSEEN_FAMILY_TOOLS, *CONFIRMATION_TOOL_SETS.values()]
    seeds = [seed for members in sets for seed in members]
    assert len(seeds) == len(set(seeds))  # all disjoint
    assert [len(m) for m in CONFIRMATION_TOOL_SETS.values()] == [16, 8, 8]
    for members in CONFIRMATION_TOOL_SETS.values():
        with pytest.raises(ValueError, match=rf"\[{members[0]}\]"):
            check_training_tools([100, members[0]])


def test_confirmation_tools_cover_each_family_without_changing_earlier_tools():
    from effector_geometry import GeneratorConfig, generate
    from effector_geometry.model import CONFIRMATION_SHAPES
    from effector_geometry.protocol import (
        CONFIRMATION_HELD_OUT_TOOLS,
        CONFIRMATION_NEW_FAMILY_TOOLS,
        CONFIRMATION_UNSEEN_TOOLS,
    )

    def head(seed):
        return protocol_tool(seed).topology.split(":")[-1]

    assert protocol_tool(300).digest == generate(300, GeneratorConfig(heads=UNSEEN_SHAPES)).digest
    assert {head(s) for s in CONFIRMATION_HELD_OUT_TOOLS} <= set(TRAIN_SHAPES)
    assert [head(s) for s in CONFIRMATION_UNSEEN_TOOLS] == ["hammer"] * 4 + ["hook"] * 4
    assert {head(s) for s in CONFIRMATION_NEW_FAMILY_TOOLS} == set(CONFIRMATION_SHAPES)
    assert not set(CONFIRMATION_SHAPES) & (set(TRAIN_SHAPES) | set(UNSEEN_SHAPES))


def test_confirmation_and_diagnostics_use_the_follow_up_arms():
    from effector_geometry.geometry_encoder import POINT_CLOUD_LAYOUTS
    from effector_geometry.policies import RECURRENT_POINTNET_POLICIES, geometry_mode_for_policy
    from effector_geometry.probes import CLOUD_PROBES, MEMORY_PROBES, PROBES
    from effector_geometry.protocol import (
        CONFIRMATION_ARMS,
        CONFIRMATION_COMPARISONS,
        DIAGNOSTIC_RUNS,
        FOLLOW_UP_ARMS,
    )

    assert set(CONFIRMATION_ARMS) <= set(FOLLOW_UP_ARMS)
    assert all(
        a in CONFIRMATION_ARMS and b in CONFIRMATION_ARMS for a, b in CONFIRMATION_COMPARISONS
    )
    for arm, probes in DIAGNOSTIC_RUNS.items():
        policy, geometry_obs, _ = FOLLOW_UP_ARMS[arm]
        assert probes and set(probes) <= set(PROBES)
        # Cloud probes need an observed PointNet cloud, the memory probe a recurrent policy.
        if set(probes) & set(CLOUD_PROBES):
            assert geometry_mode_for_policy(policy, geometry_obs) in POINT_CLOUD_LAYOUTS
        if set(probes) & set(MEMORY_PROBES):
            assert policy in ("lstm", *RECURRENT_POINTNET_POLICIES)
    # memory_pointnet gets every probe: the shape, the memory and each cloud error.
    assert set(DIAGNOSTIC_RUNS["memory_pointnet"]) == set(PROBES)
