"""Contact starts: saved arm states with the tool just behind the disk.

Training can begin a share of path episodes from these states instead of the
fixed arm pose. PPO then sees the disk being pushed from the first iteration
instead of having to discover pushing; under every path reward tried, about
one seed in ten never did. Each start stores the path it was recorded for, so
the disk, the path and the arm stay consistent. ``scripts/make_contact_starts.py``
records them with the scripted controller; this module is batched PyTorch only.
"""

from pathlib import Path

import torch

CONTACT_STARTS_FORMAT = 1


def save_contact_starts(path, params, joint_pos, joint_vel, tool_digest: str, info: dict):
    """Save path parameters (N, 5) with the arm joint state (N, J) recorded for each."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite contact starts: {path}")
    data = {
        "format": CONTACT_STARTS_FORMAT,
        "tool_digest": tool_digest,
        "params": params.detach().float().cpu(),
        "joint_pos": joint_pos.detach().float().cpu(),
        "joint_vel": joint_vel.detach().float().cpu(),
        "info": dict(info),
    }
    _check(data, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


def load_contact_starts(path, tool_digest: str | None = None) -> dict:
    """Load and check contact starts; with ``tool_digest``, require the same tool."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    _check(data, path)
    if tool_digest is not None and data["tool_digest"] != tool_digest:
        raise ValueError(
            f"Contact starts in {path} were recorded with tool {data['tool_digest'][:12]}, "
            f"not {tool_digest[:12]}"
        )
    return data


def _check(data, path):
    if not isinstance(data, dict) or data.get("format") != CONTACT_STARTS_FORMAT:
        raise ValueError(f"Unsupported contact start format in {path}")
    params, joint_pos, joint_vel = data["params"], data["joint_pos"], data["joint_vel"]
    count = params.shape[0]
    if count == 0 or params.shape != (count, 5):
        raise ValueError(f"Contact starts in {path} need path parameters of shape (N, 5)")
    if joint_pos.ndim != 2 or joint_pos.shape[0] != count or joint_vel.shape != joint_pos.shape:
        raise ValueError(f"Contact starts in {path} need one joint state per path")


def choose_contact_starts(
    count: int, probability: float, num_starts: int, generator=None, device="cpu"
):
    """Which of ``count`` resetting episodes use a contact start, and which start each uses."""
    use = torch.rand(count, generator=generator, device=device) < probability
    index = torch.randint(num_starts, (count,), generator=generator, device=device)
    return use, index
