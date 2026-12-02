"""Evaluation protocol for the multi-tool experiments (issues #2 and #5).

Fixed before running comparisons; the README section "Evaluation protocol" gives
the question and the reasoning. Change these values only by a new protocol version
recorded in the README, never after looking at held-out results.

Version 2 replaced the single aware-versus-blind comparison of version 1 by three
policies (blind, memory, and raw-point geometry). Version 3 adds:
- ``pointnet``: a permutation-invariant PointNet geometry encoder over 128 mount-
  frame surface points + unit normals, testing whether a dedicated shape encoder
  reduces the memorization gap seen with the raw 64-point MLP;
- ``UNSEEN_FAMILY_TOOLS`` (seeds 300-307): 8 out-of-distribution held-out tools
  generated from ``UNSEEN_SHAPES`` (``hammer`` and ``hook``), testing true unseen-
  family generalization alongside ``HELD_OUT_TOOLS`` (seeds 200-207).

Version 4 (2 December) keeps every earlier setting and adds a confirmation: the
held-out and unseen-family tools have guided two design decisions (the ablation's
choice of ``pointnet64_xyz`` and the follow-up's ``memory_pointnet``), so the final
claims are checked on new tools that no decision has seen (``CONFIRMATION_TOOL_SETS``,
including a new family, ``CONFIRMATION_SHAPES``). It also fixes diagnostic probes of
what ``memory_pointnet`` relies on (``DIAGNOSTIC_RUNS``, ``effector_geometry.probes``).
"""

from .generator import generate
from .model import CONFIRMATION_SHAPES, UNSEEN_SHAPES, GeneratorConfig, Tool

PROTOCOL_VERSION = 4

# Generator seeds (default ``GeneratorConfig`` for training and seen-distribution
# held-out tools; ``UNSEEN_SHAPES`` for out-of-distribution unseen-family tools).
# Held-out tools are never used for training, contact starts, tuning or selection.
TRAINING_TOOLS = tuple(range(100, 116))
HELD_OUT_TOOLS = tuple(range(200, 208))
UNSEEN_FAMILY_TOOLS = tuple(range(300, 308))
TOOL_SETS = {
    "held-out tools": HELD_OUT_TOOLS,
    "unseen-family tools": UNSEEN_FAMILY_TOOLS,
    "training tools": TRAINING_TOOLS,
}

# Held-out tools outside the training tools' range on any shape descriptor, named
# before any result: 202 is longer (30 cm; training at most 25 cm), 204 has the
# only head type absent from training (prism) and is slightly longer (25.7 cm),
# 206 has the largest lever arm and tip offset (13 and 11 cm; training at most
# 11 and 9 cm).
EXTRAPOLATION_TOOLS = (202, 204, 206)

# Frozen evaluation paths: scenario seed and paths per type (straight and curve).
EVALUATION_PATH_SEED = 2002
EVALUATION_PATHS_PER_TYPE = 128

# PPO seeds per policy; each policy is evaluated at its final checkpoint.
TRAINING_SEEDS = tuple(range(1, 11))

# Environments and PPO iterations of every study run, set from the B200 benchmark
# (24 November) before the first comparison run: job 16's 1000 updates with four
# times the samples per update (16 tools x 1024 worlds), about 12 min per MLP seed.
TRAINING_ENVS = 16384
TRAINING_ITERATIONS = 1000

# Policy arms: (train_pushing.py --policy, --geometry-obs). They share everything
# else (reward, contact starts, environments, iterations, seeds).
POLICY_ARMS = {
    "blind": ("mlp", False),  # current observation only
    "memory": ("lstm", False),  # can infer the tool from the history of interaction
    "rma": ("rma", False),  # 256-unit LSTM distilled from PointNet teacher's 64-D latent
    "rma_tcn": ("rma_tcn", False),  # 50-step 1D-TCN distilled from PointNet teacher
    "geometry": ("mlp", True),  # told 64 z-sorted surface points directly in the MLP
    "pointnet": ("pointnet", True),  # told 128 surface points + normals via PointNet
}

# Planned comparisons on the primary metric, each with a 95 % bootstrap interval.
COMPARISONS = (
    ("geometry", "blind"),  # value of raw point coordinates
    ("memory", "blind"),  # value of inferring shape from interaction
    ("geometry", "memory"),  # raw point coordinates vs interaction
    ("pointnet", "blind"),  # value of PointNet geometry encoding
    ("pointnet", "geometry"),  # dedicated PointNet encoder vs raw point MLP
    ("pointnet", "memory"),  # PointNet geometry encoding vs interaction
    ("rma", "blind"),  # value of supervised RMA latent adaptation
    ("rma", "memory"),  # supervised latent distillation vs end-to-end RL (same LSTM)
    ("rma", "pointnet"),  # online history adaptation vs privileged PointNet teacher
    ("rma", "rma_tcn"),  # unbounded LSTM memory vs finite 50-step TCN window
)

# Ablation of the v3 result "pointnet generalizes to unseen tools better than
# geometry". The two differ in four ways: encoder, 128 vs 64 points, normals, and
# per-episode point resampling in training. Arms: (--policy, --geometry-obs,
# --point-augmentation); each comparison changes one of these. Fixed before the
# ablation runs; same training, seeds and evaluation as POLICY_ARMS.
ABLATION_ARMS = {
    "geometry": ("mlp", True, False),
    "geometry_aug": ("mlp", True, True),  # geometry MLP, points resampled per episode
    "pointnet64_xyz": ("pointnet64_xyz", True, True),  # 64 positions, PointNet encoder
    "pointnet64": ("pointnet64", True, True),  # 64 positions + normals
    "pointnet": ("pointnet", True, True),  # 128 positions + normals (protocol v3)
}
ABLATION_COMPARISONS = (
    ("geometry_aug", "geometry"),  # resampling the points in training
    ("pointnet64_xyz", "geometry_aug"),  # PointNet encoder vs MLP on the same input
    ("pointnet64", "pointnet64_xyz"),  # surface normals
    ("pointnet", "pointnet64"),  # 128 vs 64 points
)

# Follow-up of the ablation, fixed before its runs. pointnet64_xyz and memory
# generalize about equally well but fail on different tools: does a policy that is
# told the shape and can also infer from the interaction do better than either, and
# do RMA students distilled from the better teacher (pointnet64_xyz instead of the
# protocol v3 pointnet) improve? Arms: (--policy, --geometry-obs, the RMA teacher's
# --policy or None); same training, seeds and evaluation as POLICY_ARMS.
FOLLOW_UP_ARMS = {
    "memory": ("lstm", False, None),
    "pointnet64_xyz": ("pointnet64_xyz", True, None),
    "memory_pointnet": ("lstm_pointnet64_xyz", True, None),  # memory + shape encoding
    "rma": ("rma", False, "pointnet"),
    "rma_tcn": ("rma_tcn", False, "pointnet"),
    "rma_xyz": ("rma", False, "pointnet64_xyz"),
    "rma_tcn_xyz": ("rma_tcn", False, "pointnet64_xyz"),
}
FOLLOW_UP_COMPARISONS = (
    ("memory_pointnet", "pointnet64_xyz"),  # adding memory to the shape encoding
    ("memory_pointnet", "memory"),  # adding the shape encoding to memory
    ("rma_xyz", "rma"),  # the better teacher, LSTM students
    ("rma_tcn_xyz", "rma_tcn"),  # the better teacher, TCN students
    ("rma_xyz", "memory"),  # supervised adaptation vs end-to-end RL, same LSTM
)

# Protocol v4 confirmation, fixed before any result on these tools. New generator
# seeds for each kind of test tool: the training distribution (16 tools, twice the
# earlier held-out set), new instances of the hammer and hook families, and the new
# fork family. Evaluated once, with the existing final checkpoints of the arms below
# (no retraining), the same scenarios (EVALUATION_PATH_SEED) and seeds 1-10.
CONFIRMATION_HELD_OUT_TOOLS = tuple(range(400, 416))
CONFIRMATION_UNSEEN_TOOLS = tuple(range(500, 508))
CONFIRMATION_NEW_FAMILY_TOOLS = tuple(range(600, 608))
# Four hammers (500-503) and four hooks (504-507): a free draw over both families
# gave seven hammers and one hook, too few hooks to test that family.
CONFIRMATION_UNSEEN_HEADS = {
    seed: (UNSEEN_SHAPES[0],) if seed < 504 else (UNSEEN_SHAPES[1],)
    for seed in CONFIRMATION_UNSEEN_TOOLS
}
CONFIRMATION_TOOL_SETS = {
    "confirmation held-out tools": CONFIRMATION_HELD_OUT_TOOLS,
    "confirmation unseen-family tools": CONFIRMATION_UNSEEN_TOOLS,
    "confirmation new-family tools": CONFIRMATION_NEW_FAMILY_TOOLS,
}
CONFIRMATION_ARMS = ("memory_pointnet", "memory", "pointnet64_xyz")
# The follow-up's two claims for memory_pointnet, checked on each confirmation set.
CONFIRMATION_COMPARISONS = (
    ("memory_pointnet", "pointnet64_xyz"),
    ("memory_pointnet", "memory"),
)

# Diagnostic probes (``effector_geometry.probes``) of the follow-up arms: which
# probes each arm is evaluated under, on HELD_OUT_TOOLS and UNSEEN_FAMILY_TOOLS. Each
# probe is compared with the same checkpoints' unprobed evaluation, paired by seed.
# Shape: does the policy use the observed shape? Memory: does it use the history?
# The cloud probes: how much does it lose when the observed cloud is imperfect?
DIAGNOSTIC_RUNS = {
    "memory_pointnet": (
        "cloud_fixed",
        "memory_reset",
        "cloud_noise",
        "cloud_pose",
        "cloud_partial",
    ),
    "pointnet64_xyz": ("cloud_fixed", "cloud_noise", "cloud_pose", "cloud_partial"),
    "memory": ("memory_reset",),
}

# Go/no-go check before the full study: blind and geometry, these seeds, on the
# training tools.
GO_SEEDS = (1, 2, 3)
GO_MIN_TRAINING_SUCCESS = 0.5
GO_MAX_STALLED = 1


def protocol_tool(seed: int) -> Tool:
    """Build a protocol tool by seed.

    Unseen-family seeds 300-307 use ``UNSEEN_SHAPES``, the confirmation's 500-507
    hammers or hooks (``CONFIRMATION_UNSEEN_HEADS``), its new family (600-607)
    ``CONFIRMATION_SHAPES``, every other seed the default generator.
    """
    if seed in UNSEEN_FAMILY_TOOLS:
        return generate(seed, GeneratorConfig(heads=UNSEEN_SHAPES))
    if seed in CONFIRMATION_UNSEEN_HEADS:
        return generate(seed, GeneratorConfig(heads=CONFIRMATION_UNSEEN_HEADS[seed]))
    if seed in CONFIRMATION_NEW_FAMILY_TOOLS:
        return generate(seed, GeneratorConfig(heads=CONFIRMATION_SHAPES))
    return generate(seed)


def check_training_tools(seeds) -> None:
    """Refuse held-out, unseen-family or confirmation tools anywhere training data is made."""
    reserved = set(HELD_OUT_TOOLS) | set(UNSEEN_FAMILY_TOOLS)
    for members in CONFIRMATION_TOOL_SETS.values():
        reserved |= set(members)
    leaked = sorted(set(seeds) & reserved)
    if leaked:
        raise ValueError(
            f"Tools {leaked} are held out for evaluation (protocol v{PROTOCOL_VERSION})"
        )
