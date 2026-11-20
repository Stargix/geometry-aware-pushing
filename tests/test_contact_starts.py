"""Check saving, loading and choosing contact starts (no simulator needed)."""

import pytest
import torch

from effector_geometry.contact_starts import (
    choose_contact_starts,
    load_contact_starts,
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
