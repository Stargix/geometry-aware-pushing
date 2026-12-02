"""Check saving, loading and choosing contact starts (no simulator needed)."""

import pytest

torch = pytest.importorskip("torch")

from effector_geometry.contact_starts import (  # noqa: E402
    choose_contact_starts,
    choose_tool_starts,
    front_point,
    load_contact_starts,
    rim_clearance,
    save_contact_starts,
)


def starts(count=3, joints=7):
    params = torch.tensor([[0.52, 0.0, 0.0, 0.14, 0.04]] * count)
    return params, torch.randn(count, joints), torch.zeros(count, joints)


def test_contact_starts_round_trip_and_never_overwrite(tmp_path):
    path = tmp_path / "starts.pt"
    params, joint_pos, joint_vel = starts()
    save_contact_starts(path, params, joint_pos, joint_vel, "ab" * 32, {"seed": 3003})
    loaded = load_contact_starts(path, "ab" * 32)
    assert torch.equal(loaded["params"], params)
    assert torch.equal(loaded["joint_pos"], joint_pos)
    assert loaded["info"]["seed"] == 3003
    with pytest.raises(FileExistsError):
        save_contact_starts(path, params, joint_pos, joint_vel, "ab" * 32, {})


def test_contact_starts_require_the_same_tool(tmp_path):
    path = tmp_path / "starts.pt"
    save_contact_starts(path, *starts(), "ab" * 32, {})
    with pytest.raises(ValueError, match="recorded with tool"):
        load_contact_starts(path, "cd" * 32)


def test_contact_starts_need_one_joint_state_per_path(tmp_path):
    params, joint_pos, joint_vel = starts()
    with pytest.raises(ValueError, match="one joint state per path"):
        save_contact_starts(tmp_path / "a.pt", params, joint_pos[:2], joint_vel[:2], "ab", {})
    with pytest.raises(ValueError, match="shape"):
        save_contact_starts(tmp_path / "b.pt", params[:, :4], joint_pos, joint_vel, "ab", {})


def test_choose_contact_starts_uses_the_requested_share():
    generator = torch.Generator().manual_seed(0)
    use, index = choose_contact_starts(10000, 0.5, 7, generator=generator)
    assert 0.47 < use.float().mean().item() < 0.53
    assert index.min() >= 0 and index.max() < 7
    assert choose_contact_starts(100, 0.0, 7)[0].sum() == 0
    assert choose_contact_starts(100, 1.0, 7)[0].all()


def test_front_point_is_the_forward_most_point_below_the_limit():
    # Push along +y past a disk at the origin. The highest point is furthest forward,
    # so with a height limit the forward-most low point is chosen instead.
    points = torch.tensor([[[0.01, -0.05], [-0.02, -0.04], [0.0, -0.03]]])
    heights = torch.tensor([[0.02, 0.02, 0.05]])
    centre, direction = torch.zeros(1, 2), torch.tensor([[0.0, 1.0]])
    position, along, lateral, any_low = front_point(points, heights, centre, direction)
    assert torch.allclose(position, torch.tensor([[0.0, -0.03]])) and any_low.all()
    position, along, lateral, any_low = front_point(points, heights, centre, direction, 0.03)
    assert torch.allclose(position, torch.tensor([[-0.02, -0.04]]))
    assert torch.allclose(along, torch.tensor([-0.04])) and torch.allclose(
        lateral, torch.tensor([0.02])
    )
    assert not front_point(points, heights, centre, direction, 0.01)[3].any()


def test_rim_clearance_matches_the_sphere_head_from_job_16():
    # Job 16: a 3.63 cm sphere head centred 5.15 cm above the floor touches a 3 cm
    # disk (3 cm tall) at a planar centre distance of 5.92 cm. Placed 3 mm further
    # back, the sampled clearance must be about 3 mm.
    radius, height, disk_radius, top = 0.0363, 0.0515, 0.03, 0.03
    touching = disk_radius + (radius**2 - (height - top) ** 2) ** 0.5
    k = torch.arange(20000, dtype=torch.float64) + 0.5
    polar = torch.acos(1 - 2 * k / len(k))
    azimuth = torch.pi * (1 + 5**0.5) * k
    centre_x = -(touching + 0.003)
    x = centre_x + radius * torch.sin(polar) * torch.cos(azimuth)
    y = radius * torch.sin(polar) * torch.sin(azimuth)
    z = height + radius * torch.cos(polar)
    points, heights = torch.stack((x, y), dim=-1)[None], z[None]
    clearance = rim_clearance(points, heights, torch.zeros(1, 2, dtype=torch.float64), top, 0.03)
    assert abs(clearance.item() - 0.003) < 0.0005
    # Without points below the disk's top there is nothing to hit.
    assert torch.isinf(rim_clearance(points, heights + 1.0, torch.zeros(1, 2), top, 0.03)).all()


def test_choose_tool_starts_draws_from_each_worlds_own_tool():
    # Tool 0 has starts 0-2, tool 1 has starts 3-9.
    offsets, counts = torch.tensor([0, 3]), torch.tensor([3, 7])
    tools = torch.tensor([0, 1] * 2000)
    use, index = choose_tool_starts(tools, 1.0, offsets, counts, torch.Generator().manual_seed(0))
    assert use.all()
    assert ((index[tools == 0] >= 0) & (index[tools == 0] < 3)).all()
    assert ((index[tools == 1] >= 3) & (index[tools == 1] < 10)).all()
    assert set(index[tools == 1].tolist()) == set(range(3, 10))
    assert not choose_tool_starts(tools, 0.0, offsets, counts)[0].any()


def test_a_tool_without_starts_never_uses_one(tmp_path):
    # An empty file marks a tool whose close-in failed (tool 1008, a short-neck scoop).
    path = tmp_path / "empty.pt"
    empty = torch.zeros(0, 7)
    save_contact_starts(path, torch.zeros(0, 5), empty, empty, "ab" * 32, {"valid": 0})
    assert len(load_contact_starts(path, "ab" * 32)["params"]) == 0
    # Tool 1 has no starts, also as the last tool, where offset + 0 is past the table.
    offsets, counts = torch.tensor([0, 3, 3]), torch.tensor([3, 0, 4])
    tools = torch.tensor([0, 1, 2] * 2000)
    use, index = choose_tool_starts(tools, 1.0, offsets, counts, torch.Generator().manual_seed(0))
    assert use[tools != 1].all() and not use[tools == 1].any()
    assert (index[tools == 1] == 0).all()
    assert set(index[tools == 2].tolist()) == set(range(3, 7))
    use, index = choose_tool_starts(
        torch.tensor([0, 1] * 50), 1.0, torch.tensor([0, 3]), torch.tensor([3, 0])
    )
    assert not use[1::2].any() and int(index.max()) < 3
