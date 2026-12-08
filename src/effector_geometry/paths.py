"""Reference paths, path-tracking metrics and success tracking for disk pushing.

Everything here is batched PyTorch and independent of mjlab, so the path task's
geometry, negative controls and success rule can be tested without a simulator.
Positions are planar (x, y) in metres. A path is described by one parameter row:

    (start_x, start_y, heading, span, offset)

The path runs from ``start`` for ``span`` metres along ``heading`` (radians from
+x). A curve adds a single-bend lateral displacement ``offset * sin(pi * u)``,
u in [0, 1], positive to the left of the heading. Straight paths have offset 0,
so a straight path and a curve with the same first four parameters share both
start and end positions. A row may have a sixth value, the number of bends (1 if
absent): with 2, the displacement ``offset * sin(2 * pi * u)`` is an S-curve.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

FAMILIES = ("straight", "curve")
SCENARIO_FORMAT = 1


@dataclass(frozen=True)
class PathRanges:
    """Sampling ranges, relative to the environment origin.

    The start range matches the existing disk reset region. Record the ranges used
    for a run and freeze them before training.
    """

    start_x: tuple[float, float] = (0.50, 0.54)
    start_y: tuple[float, float] = (-0.04, 0.04)
    heading: tuple[float, float] = (0.0, 0.0)
    span: tuple[float, float] = (0.12, 0.16)
    offset: tuple[float, float] = (0.035, 0.045)


@dataclass(frozen=True)
class NewPath:
    """A protocol v14 kind of path: an evaluation curve with one thing changed."""

    compare_with: str
    """The kind it differs from in one thing."""
    straight: bool = False
    """Without the curve's bend."""
    turn: float = 0.0
    """Heading in degrees, to the side the curve bends to (left and right occur)."""
    longer: float = 0.0
    """Added to the span (m)."""
    offset: tuple[float, float] | None = None
    """Another range for the size of the bend (m); None keeps the curve's own."""
    bends: int = 1


# No policy trains on these. All 48 test tools can follow them within the arm's reach:
# spans of up to 22 cm from the farthest start, but not 24 cm. The S-curve's bends stay
# above the 2.5 cm success rule, so pushing straight to its end fails.
NEW_PATHS = {
    "turned_45": NewPath("straight", straight=True, turn=45.0),
    "turned_90": NewPath("straight", straight=True, turn=90.0),
    "long_straight": NewPath("straight", straight=True, longer=0.06),
    "long_curve": NewPath("curve", longer=0.06),
    "sharp_curve": NewPath("curve", offset=(0.055, 0.065)),
    "s_curve": NewPath("long_curve", longer=0.06, offset=(0.030, 0.035), bends=2),
}


@dataclass(frozen=True)
class PathSuccessCfg:
    """Evaluation rule from issue #10; freeze before training."""

    checkpoint_fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    checkpoint_radius: float = 0.025
    max_cross_track: float = 0.025
    hold_time: float = 0.3


@dataclass(frozen=True)
class PathTaskCfg:
    ranges: PathRanges = field(default_factory=PathRanges)
    success: PathSuccessCfg = field(default_factory=PathSuccessCfg)
    lookahead: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08)
    resolution: int = 65
    curve_probability: float = 0.5
    curve_ranges: PathRanges | None = None
    """Other ranges for the curves; None samples them from ``ranges`` too."""


# Training paths of protocol v16. They cover the straight and single-bend kinds of
# NEW_PATHS; S-curves stay unseen. A sharp bend already starts and ends up to 60 degrees
# off the heading, so curves turn less than straight paths.
VARIED_PATHS = PathTaskCfg(
    ranges=PathRanges(heading=(-math.pi / 2, math.pi / 2), span=(0.12, 0.22)),
    curve_ranges=PathRanges(
        heading=(-math.pi / 4, math.pi / 4), span=(0.12, 0.22), offset=(0.035, 0.065)
    ),
)


def _uniform(bounds, shape, generator, device):
    low, high = bounds
    sample = torch.rand(shape, generator=generator, device=device)
    return low + (high - low) * sample


def sample_paths(
    count: int,
    ranges: PathRanges = PathRanges(),
    curve_probability: float = 0.5,
    generator: torch.Generator | None = None,
    device="cpu",
    curve_ranges: PathRanges | None = None,
) -> torch.Tensor:
    """Sample path parameters, mixing straight paths and curves bending either way.

    ``curve_ranges`` samples the curves from other ranges than the straight paths.
    """
    params = sample_bases(count, ranges, generator, device)
    curve = torch.rand(count, generator=generator, device=device) < curve_probability
    if curve_ranges is not None:
        curves = sample_bases(count, curve_ranges, generator, device)
        params = torch.where(curve[:, None], curves, params)
    params[:, 4] *= curve
    return params


def sample_bases(
    count: int,
    ranges: PathRanges = PathRanges(),
    generator: torch.Generator | None = None,
    device="cpu",
) -> torch.Tensor:
    """Sample curve parameters with random bend direction (offset sign)."""
    columns = [
        _uniform(ranges.start_x, count, generator, device),
        _uniform(ranges.start_y, count, generator, device),
        _uniform(ranges.heading, count, generator, device),
        _uniform(ranges.span, count, generator, device),
        _uniform(ranges.offset, count, generator, device),
    ]
    sign = torch.randint(0, 2, (count,), generator=generator, device=device) * 2 - 1
    columns[4] = columns[4] * sign
    return torch.stack(columns, dim=-1)


def paired_scenarios(count: int, seed: int, ranges: PathRanges = PathRanges()) -> dict:
    """Paired straight and curved evaluation paths with identical start and end.

    Sampling uses a CPU generator so the result depends only on the seed, count
    and ranges, not on the device or global random state.
    """
    generator = torch.Generator().manual_seed(seed)
    curves = sample_bases(count, ranges, generator)
    straight = curves.clone()
    straight[:, 4] = 0.0
    return {
        "format": SCENARIO_FORMAT,
        "seed": seed,
        "ranges": asdict(ranges),
        "families": {"straight": straight.tolist(), "curve": curves.tolist()},
    }


def new_path_scenarios(count: int, seed: int, ranges: PathRanges = PathRanges()) -> dict:
    """``NEW_PATHS`` made from the curves of ``paired_scenarios(count, seed, ranges)``.

    Path i of every kind starts where the paired scenarios' path i starts, so each kind
    can be compared with the evaluations on those scenarios. Rows have six values.
    """
    scenarios = paired_scenarios(count, seed, ranges)
    curves = torch.tensor(scenarios["families"]["curve"])
    side = torch.sign(curves[:, 4])
    size = (curves[:, 4].abs() - ranges.offset[0]) / (ranges.offset[1] - ranges.offset[0])
    families = {}
    for name, kind in NEW_PATHS.items():
        rows = torch.cat((curves, torch.full((count, 1), float(kind.bends))), dim=1)
        rows[:, 2] += side * math.radians(kind.turn)
        rows[:, 3] += kind.longer
        if kind.straight:
            rows[:, 4] = 0.0
        elif kind.offset is not None:
            low, high = kind.offset
            rows[:, 4] = side * (low + (high - low) * size)
        families[name] = rows.tolist()
    return scenarios | {"families": families}


def save_scenarios(scenarios: dict, path: Path) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen scenarios: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scenarios, indent=2) + "\n")


def load_scenarios(path: Path) -> dict:
    scenarios = json.loads(Path(path).read_text())
    if scenarios.get("format") != SCENARIO_FORMAT:
        raise ValueError(f"Unsupported scenario format in {path}")
    if set(scenarios["families"]) not in (set(FAMILIES), set(NEW_PATHS)):
        raise ValueError(f"Scenario file must define the families {FAMILIES} or {tuple(NEW_PATHS)}")
    return scenarios


def path_points(params: torch.Tensor, resolution: int = 65) -> torch.Tensor:
    """Polyline approximation of each path, shape (B, resolution, 2)."""
    u = torch.linspace(0.0, 1.0, resolution, device=params.device, dtype=params.dtype)
    start, heading, span, offset = params[:, :2], params[:, 2], params[:, 3], params[:, 4]
    tangent = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)
    normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=-1)
    bends = params[:, 5:6] if params.shape[1] > 5 else 1.0
    along = span[:, None, None] * u[None, :, None] * tangent[:, None, :]
    wave = torch.sin(math.pi * bends * u[None, :])
    across = (offset[:, None] * wave)[..., None] * normal[:, None, :]
    return start[:, None, :] + along + across


def arc_lengths(points: torch.Tensor) -> torch.Tensor:
    """Cumulative arc length at each polyline vertex, shape (B, N)."""
    segments = torch.linalg.vector_norm(points[:, 1:] - points[:, :-1], dim=-1)
    return torch.cat((torch.zeros_like(segments[:, :1]), segments.cumsum(dim=-1)), dim=-1)


def project(position: torch.Tensor, points: torch.Tensor, lengths: torch.Tensor | None = None):
    """Project planar positions onto their paths.

    Returns arc length of the closest path point, cross-track distance, and the
    unit tangent there. Endpoints clamp, so a disk beyond the end reports the
    distance to the endpoint.
    """
    lengths = arc_lengths(points) if lengths is None else lengths
    start, end = points[:, :-1], points[:, 1:]
    segment = end - start
    squared = (segment * segment).sum(dim=-1).clamp_min(1e-12)
    t = (((position[:, None, :] - start) * segment).sum(dim=-1) / squared).clamp(0.0, 1.0)
    closest = start + t[..., None] * segment
    distance = torch.linalg.vector_norm(position[:, None, :] - closest, dim=-1)
    best = distance.argmin(dim=-1, keepdim=True)
    cross_track = distance.gather(1, best).squeeze(1)
    t_best = t.gather(1, best).squeeze(1)
    segment_length = squared.gather(1, best).squeeze(1).sqrt()
    progress = lengths.gather(1, best).squeeze(1) + t_best * segment_length
    index = best[..., None].expand(-1, -1, 2)
    tangent = segment.gather(1, index).squeeze(1) / segment_length[:, None]
    return progress, cross_track, tangent


def point_at(points: torch.Tensor, lengths: torch.Tensor, arc: torch.Tensor) -> torch.Tensor:
    """Interpolate path positions at arc lengths ``arc`` (B, K), clamped to the path."""
    arc = torch.minimum(arc.clamp_min(0.0), lengths[:, -1:])
    index = torch.searchsorted(lengths.contiguous(), arc.contiguous(), right=True)
    index = index.clamp(1, lengths.shape[1] - 1)
    low, high = lengths.gather(1, index - 1), lengths.gather(1, index)
    t = ((arc - low) / (high - low).clamp_min(1e-12))[..., None]
    gather = lambda i: points.gather(1, i[..., None].expand(-1, -1, 2))  # noqa: E731
    return gather(index - 1) + t * (gather(index) - gather(index - 1))


def lookahead_points(
    position: torch.Tensor,
    points: torch.Tensor,
    lengths: torch.Tensor,
    progress: torch.Tensor,
    distances: tuple[float, ...],
) -> torch.Tensor:
    """Path points ahead of ``progress``, relative to ``position``, shape (B, K, 2)."""
    offsets = torch.tensor(distances, device=points.device, dtype=points.dtype)
    targets = point_at(points, lengths, progress[:, None] + offsets[None, :])
    return targets - position[:, None, :]


class PathTracker:
    """Per-episode checkpoint order, worst cross-track error and stable finish time."""

    def __init__(self, num_envs: int, cfg: PathSuccessCfg = PathSuccessCfg(), device="cpu"):
        self.cfg = cfg
        self.fractions = torch.tensor(cfg.checkpoint_fractions, device=device)
        self.next_checkpoint = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.max_cross_track = torch.zeros(num_envs, device=device)
        self.best_progress = torch.zeros(num_envs, device=device)
        self.stable_time = torch.zeros(num_envs, device=device)
        self.succeeded = torch.zeros(num_envs, dtype=torch.bool, device=device)
        # True only on the update where success was first reached (one-time bonus).
        self.newly_succeeded = torch.zeros(num_envs, dtype=torch.bool, device=device)

    @property
    def num_checkpoints(self) -> int:
        return len(self.cfg.checkpoint_fractions)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.next_checkpoint[ids] = 0
        self.max_cross_track[ids] = 0.0
        self.best_progress[ids] = 0.0
        self.stable_time[ids] = 0.0
        self.succeeded[ids] = False
        self.newly_succeeded[ids] = False

    def checkpoints(self, points: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        arc = lengths[:, -1:] * self.fractions[None, :]
        return point_at(points, lengths, arc)

    def update(self, position, points, lengths, stable, dt) -> None:
        """Advance tracking with planar disk positions and a per-env stable flag."""
        progress, cross_track, _ = project(position, points, lengths)
        self.max_cross_track = torch.maximum(self.max_cross_track, cross_track)
        self.best_progress = torch.maximum(self.best_progress, progress)
        targets = self.checkpoints(points, lengths)
        rows = torch.arange(position.shape[0], device=position.device)
        # Several checkpoints can be passed in one step; each must be reached in order.
        for _ in range(self.num_checkpoints):
            pending = self.next_checkpoint < self.num_checkpoints
            index = self.next_checkpoint.clamp(max=self.num_checkpoints - 1)
            near = torch.linalg.vector_norm(position - targets[rows, index], dim=-1)
            self.next_checkpoint += (pending & (near <= self.cfg.checkpoint_radius)).long()
        finished = self.all_checkpoints() & stable
        self.stable_time = torch.where(
            finished, self.stable_time + dt, torch.zeros_like(self.stable_time)
        )
        self.newly_succeeded = self.success_now() & ~self.succeeded
        self.succeeded |= self.newly_succeeded

    def all_checkpoints(self) -> torch.Tensor:
        return self.next_checkpoint >= self.num_checkpoints

    def success_now(self) -> torch.Tensor:
        return (
            self.all_checkpoints()
            & (self.max_cross_track <= self.cfg.max_cross_track)
            & (self.stable_time >= self.cfg.hold_time - 1e-6)
        )

    def failure_reason(self) -> list[str]:
        """Human-readable reason per environment, for traces and negative controls."""
        reasons = []
        for i in range(self.next_checkpoint.shape[0]):
            if self.succeeded[i]:
                reasons.append("success")
            elif self.max_cross_track[i] > self.cfg.max_cross_track:
                reasons.append(f"cross-track {self.max_cross_track[i].item() * 100:.1f} cm")
            elif not self.all_checkpoints()[i]:
                count = self.next_checkpoint[i].item()
                reasons.append(f"checkpoints {count}/{self.num_checkpoints}")
            else:
                reasons.append("no stable finish")
        return reasons
