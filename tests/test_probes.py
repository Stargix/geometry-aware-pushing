"""Check the diagnostic probes' observed clouds (protocol v4)."""

import numpy as np
import pytest

from effector_geometry import generate
from effector_geometry.geometry_encoder import AUGMENT_BANK_POINTS, tool_point_cloud_features
from effector_geometry.probes import (
    CLOUD_PROBES,
    MEMORY_PROBES,
    MEMORY_WINDOW_PROBES,
    MEMORY_WINDOWS,
    NOISE_STD,
    OBJECT_PROBES,
    OFFSET_PROBES,
    POSE_ROTATION_DEG,
    POSE_TRANSLATION_M,
    POSTURE_PROBES,
    PROBES,
    REGION_PROBES,
    START_OFFSETS_CM,
    TIP_REGION_DEPTH,
    memory_reset_interval,
    probe_clouds,
    region_is_empty,
    region_mask,
    start_offset,
    surface_regions,
)

TOOL = generate(15)
FIXED = generate(100)


def clouds(probe, channels=6, worlds=8, count=64, tool=TOOL):
    return probe_clouds(probe, tool, worlds, count, channels, fixed_tool=FIXED)


def test_every_probe_is_described_and_of_exactly_one_kind():
    kinds = (set(CLOUD_PROBES), set(MEMORY_PROBES), set(POSTURE_PROBES), set(OFFSET_PROBES),
             set(OBJECT_PROBES))  # fmt: skip
    assert set(PROBES) == set.union(*kinds)
    assert sum(len(k) for k in kinds) == len(PROBES)


def test_start_offsets_raise_or_move_back_by_their_centimetres():
    assert start_offset("start_raise3") == pytest.approx((0.0, 0.0, 0.03))
    assert start_offset("start_raise9") == pytest.approx((0.0, 0.0, 0.09))
    assert start_offset("start_back6") == pytest.approx((-0.06, 0.0, 0.0))
    assert start_offset("start_shared") is None and start_offset(None) is None
    # Each raise has a move back of the same length.
    for k in START_OFFSETS_CM:
        up, back = start_offset(f"start_raise{k}"), start_offset(f"start_back{k}")
        assert np.linalg.norm(up) == pytest.approx(np.linalg.norm(back)) == pytest.approx(k / 100)


@pytest.mark.parametrize("probe", CLOUD_PROBES)
@pytest.mark.parametrize("channels", [3, 6])
def test_cloud_probes_give_one_reproducible_cloud_per_world(probe, channels):
    first = clouds(probe, channels)
    assert first.shape == (8, 64, channels) and first.dtype == np.float32
    assert np.isfinite(first).all()
    assert np.array_equal(first, clouds(probe, channels))
    canonical = tool_point_cloud_features(TOOL, count=64)[:, :channels]
    # Every probe changes what is observed; all but cloud_fixed differ per world.
    assert not np.allclose(first[0], canonical)
    if probe != "cloud_fixed":
        assert not np.allclose(first[0], first[1])
    # Positions and normals stay paired: the 3-channel cloud is the 6-channel one's start.
    assert np.array_equal(clouds(probe, 3), clouds(probe, 6)[..., :3])


def test_cloud_fixed_shows_the_fixed_tool_whatever_is_mounted():
    shown = clouds("cloud_fixed", tool=TOOL)
    expected = tool_point_cloud_features(FIXED, count=64)
    assert np.array_equal(shown, np.broadcast_to(expected, shown.shape))
    assert np.array_equal(shown, clouds("cloud_fixed", tool=generate(3)))
    with pytest.raises(ValueError):
        probe_clouds("cloud_fixed", TOOL, 2, 64, 3)


def test_cloud_noise_moves_positions_by_the_noise_and_keeps_normals():
    noisy = clouds("cloud_noise", worlds=64)
    canonical = tool_point_cloud_features(TOOL, count=64)
    offsets = noisy[..., :3] - canonical[:, :3]
    assert offsets.std() == pytest.approx(NOISE_STD, rel=0.05)
    assert abs(offsets.mean()) < 0.1 * NOISE_STD
    assert np.array_equal(noisy[..., 3:], np.broadcast_to(canonical[:, 3:], noisy[..., 3:].shape))


def test_cloud_pose_is_a_small_rigid_motion_of_the_canonical_cloud():
    moved = clouds("cloud_pose")
    canonical = tool_point_cloud_features(TOOL, count=64)
    for world in moved:
        # Rigid: pairwise distances and unit normals are kept.
        before = np.linalg.norm(canonical[:, None, :3] - canonical[None, :, :3], axis=-1)
        after = np.linalg.norm(world[:, None, :3] - world[None, :, :3], axis=-1)
        assert np.allclose(before, after, atol=1e-6)
        assert np.allclose(np.linalg.norm(world[:, 3:], axis=-1), 1.0, atol=1e-5)
        # Recover the rotation from the normals and the shift from the mount origin.
        rotation, *_ = np.linalg.lstsq(canonical[:, 3:], world[:, 3:], rcond=None)
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
        assert angle == pytest.approx(POSE_ROTATION_DEG, abs=0.05)
        shift = world[:, :3] - canonical[:, :3] @ rotation
        assert np.allclose(shift, shift[0], atol=1e-5)
        assert np.linalg.norm(shift[0]) == pytest.approx(POSE_TRANSLATION_M, rel=1e-3)


def test_cloud_partial_keeps_one_side_of_the_dense_surface_sample():
    partial = clouds("cloud_partial", worlds=16)
    bank = tool_point_cloud_features(TOOL, count=AUGMENT_BANK_POINTS)
    for world in partial:
        # Every point is a surface sample (position and normal) of the tool.
        distance = np.linalg.norm(world[:, None, :] - bank[None, :, :], axis=-1).min(axis=1)
        assert distance.max() < 1e-6
        # The normals' horizontal directions lie in an open half-plane: one side.
        angles = np.sort(np.arctan2(world[:, 4], world[:, 3]))
        gaps = np.diff(np.concatenate((angles, angles[:1] + 2 * np.pi)))
        assert gaps.max() > np.pi


def test_memory_probes_clear_the_state_at_their_interval():
    assert memory_reset_interval("memory_reset") == 1
    assert [memory_reset_interval(p) for p in MEMORY_WINDOW_PROBES] == list(MEMORY_WINDOWS)
    assert memory_reset_interval(None) is None
    assert memory_reset_interval("cloud_noise") is None
    assert set(MEMORY_WINDOW_PROBES) <= set(MEMORY_PROBES)


def test_surface_regions_label_the_canonical_cloud():
    features, head, tip = surface_regions(TOOL, 256)
    assert np.array_equal(features, tool_point_cloud_features(TOOL, count=256))
    # Both regions are present, and the tip region is the deepest TIP_REGION_DEPTH.
    assert head.any() and (~head).any()
    z = features[:, 2]
    assert np.array_equal(tip, z >= z.max() - TIP_REGION_DEPTH)
    # The head sits at the far end: its points lie deeper than the support's on average.
    assert z[head].mean() > z[~head].mean()


@pytest.mark.parametrize("probe", REGION_PROBES)
def test_region_probes_draw_only_from_their_region(probe):
    shown = clouds(probe, worlds=8)
    bank, head, tip = surface_regions(TOOL, AUGMENT_BANK_POINTS)
    kept = bank[region_mask(probe, head, tip)]
    for world in shown:
        distance = np.linalg.norm(world[:, None, :] - kept[None, :, :], axis=-1).min(axis=1)
        assert distance.max() < 1e-6
    if probe == "cloud_tip":
        assert shown[..., 2].min() >= bank[:, 2].max() - TIP_REGION_DEPTH - 1e-6
    if probe == "cloud_no_tip":
        assert shown[..., 2].max() < bank[:, 2].max() - TIP_REGION_DEPTH
    with pytest.raises(ValueError):
        region_mask("cloud_noise", head, tip)


def test_unknown_probe_and_layout_are_refused():
    with pytest.raises(ValueError):
        probe_clouds("memory_reset", TOOL, 2, 64, 3)
    with pytest.raises(ValueError):
        probe_clouds("cloud_noise", TOOL, 2, 64, 4)


def test_a_tool_without_the_region_is_skipped_not_failed():
    from effector_geometry.protocol import protocol_tool

    direct = protocol_tool(200)  # head mounted directly on the flange: no support
    assert direct.topology.startswith("direct")
    assert region_is_empty("cloud_support", direct)
    assert not region_is_empty("cloud_head", direct)
    assert not region_is_empty("cloud_support", TOOL)
    assert not region_is_empty("cloud_noise", direct) and not region_is_empty(None, direct)
