"""Path generation, projection and the path-tracking success rule.

torch is imported inside the tests, as in the other test modules: importing it at
collection time before MuJoCo compiles a model can abort the process on Windows
conda installs that ship two OpenMP runtimes.
"""

import math

import pytest


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def pt(torch):
    from effector_geometry import paths

    return paths


DT = 0.02


def run_trace(pt, torch, params, trace, stable_tail=0):
    """Feed a trace (T, B, 2) through the tracker; the last steps may be marked stable."""
    points = pt.path_points(params)
    lengths = pt.arc_lengths(points)
    tracker = pt.PathTracker(params.shape[0])
    for step, position in enumerate(trace):
        stable = torch.full((params.shape[0],), step >= len(trace) - stable_tail)
        tracker.update(position, points, lengths, stable, DT)
    return tracker


def follow(pt, torch, params, steps=100, hold=20):
    """Trace that follows each path exactly, then rests at the endpoint."""
    points = pt.path_points(params)
    lengths = pt.arc_lengths(points)
    arc = torch.linspace(0, 1, steps)[None, :] * lengths[:, -1:]
    moving = pt.point_at(points, lengths, arc).transpose(0, 1)
    resting = moving[-1:].expand(hold, -1, -1)
    return torch.cat((moving, resting))


def test_paired_paths_share_start_and_end(pt, torch):
    scenarios = pt.paired_scenarios(16, seed=3)
    straight = torch.tensor(scenarios["families"]["straight"])
    curve = torch.tensor(scenarios["families"]["curve"])
    a, b = pt.path_points(straight), pt.path_points(curve)
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-6)
    assert torch.allclose(a[:, -1], b[:, -1], atol=1e-6)
    assert (straight[:, 4] == 0).all()
    assert (curve[:, 4].abs() >= 0.035).all() and (curve[:, 4].abs() <= 0.045).all()
    assert (curve[:, 4] > 0).any() and (curve[:, 4] < 0).any()


def test_scenarios_are_reproducible_and_not_overwritten(pt, torch, tmp_path):
    assert pt.paired_scenarios(8, seed=5) == pt.paired_scenarios(8, seed=5)
    assert pt.paired_scenarios(8, seed=5) != pt.paired_scenarios(8, seed=6)
    path = tmp_path / "eval.json"
    pt.save_scenarios(pt.paired_scenarios(8, seed=5), path)
    loaded = pt.load_scenarios(path)
    assert loaded["families"] == pt.paired_scenarios(8, seed=5)["families"]
    assert loaded["ranges"]["span"] == list(pt.PathRanges().span)
    with pytest.raises(FileExistsError):
        pt.save_scenarios(pt.paired_scenarios(8, seed=5), path)


def test_sampling_respects_ranges(pt, torch):
    ranges = pt.PathRanges()
    params = pt.sample_paths(512, ranges, generator=torch.Generator().manual_seed(0))
    assert params[:, 3].min() >= ranges.span[0] and params[:, 3].max() <= ranges.span[1]
    curved = params[:, 4] != 0
    assert 0.4 < curved.float().mean() < 0.6


def test_projection_of_points_on_and_beside_a_straight_path(pt, torch):
    params = torch.tensor([[0.5, 0.0, 0.0, 0.14, 0.0]] * 3)
    points = pt.path_points(params)
    position = torch.tensor([[0.57, 0.0], [0.57, 0.01], [0.70, 0.0]])
    progress, cross_track, tangent = pt.project(position, points)
    assert torch.allclose(progress, torch.tensor([0.07, 0.07, 0.14]), atol=1e-5)
    assert torch.allclose(cross_track, torch.tensor([0.0, 0.01, 0.06]), atol=1e-5)
    assert torch.allclose(tangent, torch.tensor([[1.0, 0.0]] * 3), atol=1e-5)


def test_heading_rotates_the_path(pt, torch):
    params = torch.tensor([[0.0, 0.0, math.pi / 2, 0.1, 0.0]])
    assert torch.allclose(pt.path_points(params)[0, -1], torch.tensor([0.0, 0.1]), atol=1e-6)


def test_lookahead_is_relative_and_clamped_to_the_end(pt, torch):
    params = torch.tensor([[0.5, 0.0, 0.0, 0.14, 0.0]])
    points = pt.path_points(params)
    lengths = pt.arc_lengths(points)
    position = torch.tensor([[0.6, 0.0]])
    ahead = pt.lookahead_points(position, points, lengths, torch.tensor([0.1]), (0.02, 0.08))
    assert torch.allclose(ahead[0], torch.tensor([[0.02, 0.0], [0.04, 0.0]]), atol=1e-5)


def test_following_the_path_succeeds_for_both_families(pt, torch):
    scenarios = pt.paired_scenarios(8, seed=1)
    for family in ("straight", "curve"):
        params = torch.tensor(scenarios["families"][family])
        tracker = run_trace(pt, torch, params, follow(pt, torch, params), stable_tail=20)
        assert tracker.succeeded.all(), (family, tracker.failure_reason())


def test_stationary_trace_fails(pt, torch):
    params = torch.tensor(pt.paired_scenarios(4, seed=2)["families"]["curve"])
    start = pt.path_points(params)[:, 0]
    tracker = run_trace(pt, torch, params, start.expand(120, -1, -1), stable_tail=120)
    assert not tracker.succeeded.any()
    assert all(reason.startswith("checkpoints 0/") for reason in tracker.failure_reason())


def test_chord_to_curve_endpoint_fails_on_cross_track(pt, torch):
    params = torch.tensor(pt.paired_scenarios(8, seed=4)["families"]["curve"])
    straight = params.clone()
    straight[:, 4] = 0.0
    # The straight chord ends within tolerance of the curve's endpoint and rests there.
    tracker = run_trace(pt, torch, params, follow(pt, torch, straight), stable_tail=20)
    end_error = torch.linalg.vector_norm(
        pt.path_points(straight)[:, -1] - pt.path_points(params)[:, -1], dim=-1
    )
    assert (end_error < 1e-6).all()
    assert not tracker.succeeded.any()
    assert all(reason.startswith("cross-track") for reason in tracker.failure_reason())


def test_finish_must_be_held(pt, torch):
    params = torch.tensor(pt.paired_scenarios(2, seed=7)["families"]["straight"])
    trace = follow(pt, torch, params, hold=20)
    held = int(0.3 / DT)
    assert not run_trace(pt, torch, params, trace, stable_tail=held - 1).succeeded.any()
    assert run_trace(pt, torch, params, trace, stable_tail=held).succeeded.all()


def test_checkpoints_must_be_reached_in_order(pt, torch):
    params = torch.tensor([[0.5, 0.0, 0.0, 0.16, 0.0]])
    points = pt.path_points(params)
    lengths = pt.arc_lengths(points)
    tracker = pt.PathTracker(1)
    stable = torch.zeros(1, dtype=torch.bool)
    # Reaching the endpoint without passing the earlier checkpoints counts for nothing.
    tracker.update(torch.tensor([[0.66, 0.0]]), points, lengths, stable, DT)
    assert tracker.next_checkpoint.item() == 0
    for x in (0.54, 0.58, 0.62, 0.66):
        tracker.update(torch.tensor([[x, 0.0]]), points, lengths, stable, DT)
    assert tracker.all_checkpoints().item()


def test_newly_succeeded_is_set_once_and_cleared_on_reset(pt, torch):
    params = torch.tensor(pt.paired_scenarios(1, seed=3)["families"]["straight"])
    points = pt.path_points(params)
    lengths = pt.arc_lengths(points)
    tracker = pt.PathTracker(1)
    trace = follow(pt, torch, params, hold=20)
    flags = []
    for step, position in enumerate(trace):
        stable = torch.full((1,), step >= len(trace) - 20)
        tracker.update(position, points, lengths, stable, DT)
        flags.append(bool(tracker.newly_succeeded.item()))
    assert sum(flags) == 1 and tracker.succeeded.item()
    tracker.reset()
    assert not tracker.newly_succeeded.any() and not tracker.succeeded.any()
