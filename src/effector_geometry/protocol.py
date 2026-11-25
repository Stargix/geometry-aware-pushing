"""Evaluation protocol for the multi-tool experiments (issue #2).

Fixed before any multi-tool result exists; the README section "Evaluation
protocol" gives the question and the reasoning. Change these values only by a new
protocol version recorded in the README, never after looking at held-out results.

Version 2 replaces the single aware-versus-blind comparison of version 1 (which
the course feedback judged too predictable) by three policies that differ in how
they can know the tool, and adds the go/no-go check for the object fallback.
"""

PROTOCOL_VERSION = 2

# Generator seeds (default ``GeneratorConfig``). Held-out tools are never used for
# training, contact starts, tuning or checkpoint selection.
TRAINING_TOOLS = tuple(range(100, 116))
HELD_OUT_TOOLS = tuple(range(200, 208))
TOOL_SETS = {"held-out tools": HELD_OUT_TOOLS, "training tools": TRAINING_TOOLS}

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

# The three policies: (train_pushing.py --policy, --geometry-obs). They share
# everything else (reward, contact starts, environments, iterations, seeds).
POLICY_ARMS = {
    "blind": ("mlp", False),  # current observation only
    "memory": ("lstm", False),  # can infer the tool from the history of interaction
    "geometry": ("mlp", True),  # is told the tool's shape (64 surface points)
}

# Planned comparisons on the primary metric, each with a 95 % bootstrap interval.
COMPARISONS = (
    ("geometry", "blind"),  # value of being told the shape
    ("memory", "blind"),  # value of inferring it from interaction
    ("geometry", "memory"),  # what interaction leaves to explicit geometry
)

# Go/no-go check before the full study: blind and geometry, these seeds, on the
# training tools. Go if either reaches this mean success (both path types) with at
# most this many stalled seeds; otherwise one retry with twice the iterations,
# then the fallback (one tool, varying objects).
GO_SEEDS = (1, 2, 3)
GO_MIN_TRAINING_SUCCESS = 0.5
GO_MAX_STALLED = 1


def check_training_tools(seeds) -> None:
    """Refuse held-out tools anywhere training data is made."""
    leaked = sorted(set(seeds) & set(HELD_OUT_TOOLS))
    if leaked:
        raise ValueError(
            f"Tools {leaked} are held out for evaluation (protocol v{PROTOCOL_VERSION})"
        )
