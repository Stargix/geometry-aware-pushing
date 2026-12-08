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

from .paths import arc_lengths, path_points, point_at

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
    # A file may hold no starts: it marks a training tool whose close-in failed, which
    # then trains from the fixed arm pose only (choose_tool_starts).
    if not isinstance(data, dict) or data.get("format") != CONTACT_STARTS_FORMAT:
        raise ValueError(f"Unsupported contact start format in {path}")
    params, joint_pos, joint_vel = data["params"], data["joint_pos"], data["joint_vel"]
    count = params.shape[0]
    if params.shape != (count, 5):
        raise ValueError(f"Contact starts in {path} need path parameters of shape (N, 5)")
    if joint_pos.ndim != 2 or joint_pos.shape[0] != count or joint_vel.shape != joint_pos.shape:
        raise ValueError(f"Contact starts in {path} need one joint state per path")


def front_point(points, heights, centre, direction, top=None):
    """The tool point furthest along ``direction``, optionally among points below ``top``.

    ``points`` are planar tool surface points (B, P, 2), ``heights`` their heights
    above the floor (B, P), ``centre`` the disk centre (B, 2) and ``direction`` the
    unit push direction (B, 2). Returns, for that point, its position (B, 2), its
    distance along ``direction`` from the disk centre (negative behind it), its
    signed lateral offset from the line through the centre (B,), and whether any
    point qualified (B,). For a tool moved along ``direction``, this is the point
    that reaches the disk first when it is centred on the line.
    """
    relative = points - centre[:, None]
    along = (relative * direction[:, None]).sum(dim=-1)
    lateral = direction[:, None, 0] * relative[..., 1] - direction[:, None, 1] * relative[..., 0]
    allowed = torch.ones_like(along, dtype=torch.bool) if top is None else heights < top
    index = torch.where(allowed, along, torch.full_like(along, -torch.inf)).argmax(dim=-1)
    rows = torch.arange(points.shape[0], device=points.device)
    return points[rows, index], along[rows, index], lateral[rows, index], allowed.any(dim=-1)


def rim_clearance(points, heights, centre, top, radius):
    """Smallest planar distance from tool points below ``top`` to the disk rim (B,).

    Negative inside the disk's footprint; infinite when no point is below ``top``.
    """
    distance = torch.linalg.vector_norm(points - centre[:, None], dim=-1) - radius
    return torch.where(heights < top, distance, torch.full_like(distance, torch.inf)).amin(dim=-1)


def shift_for_radius(params, radius, recorded_radius: float = 0.03):
    """Contact-start paths (n, 5) for disks of another ``radius`` (n,) than the recorded one.

    The arm state was recorded with the tool a few millimetres behind the rim of a
    disk of ``recorded_radius``, in the direction of the path's first 2 cm. Moving
    the disk, and the path with it, along that direction by the difference in radius
    keeps the rim where it was: a larger disk does not start inside the tool, a
    smaller one not further away.
    """
    points = path_points(params)
    ahead = torch.full((len(params), 1), 0.02, device=params.device, dtype=params.dtype)
    direction = point_at(points, arc_lengths(points), ahead)[:, 0] - points[:, 0]
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    shifted = params.clone()
    shifted[:, :2] += direction * (radius - recorded_radius)[:, None]
    return shifted


def choose_tool_starts(tools, probability, offsets, counts, generator=None):
    """Contact starts for several tools stored back to back.

    ``tools`` is each resetting episode's tool index (n,); tool k's starts occupy
    ``offsets[k]`` to ``offsets[k] + counts[k]`` of the combined table. Returns
    which episodes use a contact start and the combined-table index of each. A tool
    without starts (count 0) never uses one; its episodes get index 0, which the
    caller discards, so the combined table must not be empty.
    """
    use = torch.rand(len(tools), generator=generator, device=tools.device) < probability
    draw = torch.rand(len(tools), generator=generator, device=tools.device)
    available = counts[tools]
    within = torch.minimum((draw * available).long(), (available - 1).clamp(min=0))
    use = use & (available > 0)
    index = torch.where(use, offsets[tools] + within, torch.zeros_like(within))
    return use, index


def choose_contact_starts(
    count: int, probability: float, num_starts: int, generator=None, device="cpu"
):
    """Which of ``count`` resetting episodes use a contact start, and which start each uses."""
    use = torch.rand(count, generator=generator, device=device) < probability
    index = torch.randint(num_starts, (count,), generator=generator, device=device)
    return use, index
