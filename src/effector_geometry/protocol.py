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

Version 5 (2 December) keeps every earlier setting and asks whether more training
tools, or training tools that cover longer tools, improve generalization
(``SCALING_ARMS``): nested banks of 64, 256 and 1,024 generator tools against the
16 training tools, and a 256-tool bank stretched towards long tools.

Version 6 (3 December) trains nothing new and asks what the 256-tool policies use
(``ANALYSIS_*``): how much interaction history the memory needs, which part of the
tool the shape encoder reads, and which tool properties favour memory or shape, on
200 new analysis tools.

Version 7 (4 December) adds one probe (``POSTURE_*``): every tool starts from one
shared arm posture, to test whether the policies recognise the tool from its start.

Version 8 (4 December) repeats that probe with the shared start kept within the
starts seen in training (``POSTURE_IN_RANGE_PROBE``).

Version 9 (5 December) moves each tool's own start by fixed offsets (``OFFSET_*``):
raised, or moved back at the same height, to separate reading the tool from the
start height from a general sensitivity to an unfamiliar start.

Version 10 (5 December) trains ``memory_pointnet`` on the stretched 256-tool bank
with a privileged critic, a per-world tolerance curriculum, and both
(``pushing_task.pushing_cfg``), aimed at the near-misses v9 found to dominate its
failures. The tools, paths, success rule and evaluation are unchanged.

Version 11 (6 December) trains nothing new: existing checkpoints push other objects
than the training disk (``OBJECT_*``; size, mass, friction or shape changed), which
the policies never observe, to test how far pushing transfers and whether the
memory helps with an unannounced object.

Version 12 (6 December) trains nothing new: existing checkpoints push with 48 new tools
(``NOVEL_*``), most of them unlike anything the training generator makes: new head
families, new structures (two arms, closed loops) and simplified everyday tools.

Version 13 (8 December) trains v10's best recipe on disks that differ from world to
world (``VARIED_*``, ``object_variation.ObjectRanges``), with and without memory, and
evaluates it under v11's object probes: v11 found the object to be the policies'
largest known weakness, and every policy had been trained on one disk.

Version 14 (8 December) trains nothing new: v10's best policy follows six kinds of path
it was not trained on (``paths.NEW_PATHS``: other directions, longer, sharper and
S-shaped), which shows whether training on varied paths is worth a version of its own.
It does not depend on version 13.

Version 15 (8 December, before any v13 result) adds to v13 the policy it has no
counterpart for, one disk without memory, and two more seeds for its main comparison
(``MORE_SEEDS_*``). The training recipes are unchanged.

Version 16 (8 December, after v14's results) trains on varied paths, alone and together
with v13's varied disks (``VARIED_PATH_*``, ``paths.VARIED_PATHS``): v14 found other
directions to be the best policy's largest weakness.
"""

from .generator import generate
from .model import CONFIRMATION_SHAPES, NOVEL_SHAPES, UNSEEN_SHAPES, GeneratorConfig, Tool
from .novel_tools import EVERYDAY, STRUCTURES, everyday_tool, generate_structure

PROTOCOL_VERSION = 16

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

# Protocol v5 (fixed before any v5 run): does generalization to new tools grow with
# the number of training tools, and does covering longer tools fix the failures on
# tools longer than any of the 16 training tools? Only the training tools change;
# policy, reward, contact-start share, environments, iterations and evaluation stay
# as in POLICY_ARMS.
#
# Nested banks: a K-tool arm trains on the first K seeds of SCALING_BANK, all from
# the default generator. K = 16 is TRAINING_TOOLS, so the existing memory_pointnet
# runs (seeds 1-10) are the 16-tool arm and are not retrained.
SCALING_BANK = TRAINING_TOOLS + tuple(range(1000, 2008))
SCALING_SIZES = (16, 64, 256, 1024)
# Length and lever arm of the longest of the 16 training tools (m): the range the
# stretched bank covers beyond.
SCALING_RANGE_LENGTH = 0.253
SCALING_RANGE_LEVER = 0.114
# The stretched bank has the natural 256-tool bank's size: its first 128 tools,
# plus the first 128 generator seeds from 3000 up whose length or lever arm exceeds
# the 16 training tools' (listed by scripts/tool_bank.py --stretch).
SCALING_STRETCH_SEEDS = (
    3003,
    3004,
    3005,
    3006,
    3012,
    3013,
    3016,
    3026,
    3027,
    3038,
    3041,
    3051,
    3054,
    3057,
    3063,
    3069,
    3070,
    3072,
    3078,
    3087,
    3089,
    3098,
    3108,
    3123,
    3127,
    3129,
    3130,
    3136,
    3149,
    3150,
    3155,
    3183,
    3184,
    3190,
    3191,
    3192,
    3196,
    3201,
    3204,
    3205,
    3217,
    3218,
    3223,
    3234,
    3244,
    3248,
    3251,
    3260,
    3261,
    3264,
    3265,
    3269,
    3275,
    3276,
    3290,
    3291,
    3293,
    3296,
    3301,
    3303,
    3308,
    3309,
    3311,
    3320,
    3333,
    3352,
    3353,
    3354,
    3381,
    3382,
    3384,
    3388,
    3414,
    3419,
    3420,
    3422,
    3423,
    3426,
    3437,
    3441,
    3452,
    3459,
    3461,
    3466,
    3475,
    3480,
    3489,
    3492,
    3494,
    3497,
    3500,
    3501,
    3503,
    3505,
    3518,
    3522,
    3526,
    3535,
    3540,
    3542,
    3546,
    3553,
    3564,
    3570,
    3571,
    3575,
    3576,
    3581,
    3583,
    3584,
    3589,
    3600,
    3602,
    3604,
    3607,
    3610,
    3620,
    3623,
    3624,
    3628,
    3630,
    3635,
    3653,
    3654,
    3658,
    3659,
    3665,
    3678,
)
SCALING_STRETCH_BANK = SCALING_BANK[:128] + SCALING_STRETCH_SEEDS
SCALING_ARMS = {
    "tools16": SCALING_BANK[:16],
    "tools64": SCALING_BANK[:64],
    "tools256": SCALING_BANK[:256],
    "tools1024": SCALING_BANK[:1024],
    "stretch256": SCALING_STRETCH_BANK,
}
SCALING_POLICY = "memory_pointnet"
SCALING_SEEDS = (1, 2, 3)
# Contact starts per tool: the 16-tool runs' total (16 x 4,096) split evenly, so
# every arm draws from the same number of recorded starts.
SCALING_STARTS_TOTAL = 16 * 4096
# Test tools: every held-out, unseen-family and confirmation tool. Out of range:
# those longer, or with a longer lever arm, than any of the 16 training tools
# (named before any v5 result; a test checks the list).
SCALING_TEST_TOOLS = (
    HELD_OUT_TOOLS
    + UNSEEN_FAMILY_TOOLS
    + CONFIRMATION_HELD_OUT_TOOLS
    + CONFIRMATION_UNSEEN_TOOLS
    + CONFIRMATION_NEW_FAMILY_TOOLS
)
SCALING_OUT_OF_RANGE_TOOLS = (202, 204, 206, 301, 303, 304, 306, 402, 405, 411, 500, 501, 603, 607)
# Planned comparisons, each with a 95 % bootstrap interval over seeds: success on all
# 48 test tools (and per test set) for the size arms against the 16-tool arm, and on
# the out-of-range tools for the stretched bank against the natural 256-tool bank.
SCALING_COMPARISONS = (
    ("tools1024", "tools16"),
    ("tools256", "tools16"),
    ("tools64", "tools16"),
    ("stretch256", "tools256"),
)
# Does the ranking change with more tools? These policies (FOLLOW_UP_ARMS) are also
# trained on the natural 256-tool bank, seeds 1-3; their 16-tool arms are the
# existing runs. Planned comparisons: each policy's 256-tool arm against its
# 16-tool arm, and the three pairwise differences at 256 tools against the same
# differences at 16 tools, on all 48 test tools.
SCALING_RANKING_POLICIES = ("pointnet64_xyz", "memory")
SCALING_RANKING_BANK = "tools256"
SCALING_RANKING_PAIRS = (
    ("memory_pointnet", "pointnet64_xyz"),
    ("memory_pointnet", "memory"),
    ("pointnet64_xyz", "memory"),
)
# Probes re-run at every size, as in DIAGNOSTIC_RUNS: does the balance between the
# given shape and the history shift as the training tools grow?
SCALING_PROBES = ("cloud_fixed", "memory_reset")


# Protocol v6 (3 December, fixed before any v6 run): what the policies use, on the
# 256-tool arms of all three follow-up policies (SCALING_RANKING_BANK, seeds 1-3;
# trained in v5). Evaluation and analysis only, no training.
ANALYSIS_BANK = SCALING_RANKING_BANK
ANALYSIS_ARMS = (SCALING_POLICY, *SCALING_RANKING_POLICIES)
ANALYSIS_SEEDS = SCALING_SEEDS
# Which tool properties favour which policy: 200 new tools from the default
# generator (the training distribution, so no tool is an extrapolation), never
# trained on; 32 paths per type each (scripts/analyze_tool_features.py). The
# recurrent arms also save their hidden states there (evaluate_path.py
# --save-hidden; scripts/analyze_hidden_state.py: when does the memory hold the tool's
# shape, beyond what the current observation shows?).
ANALYSIS_TOOLS = tuple(range(6000, 6200))
ANALYSIS_PATHS_PER_TYPE = 32
ANALYSIS_HIDDEN_EPISODES = 16
# Probes on HELD_OUT_TOOLS and UNSEEN_FAMILY_TOOLS (EVALUATION_PATHS_PER_TYPE paths),
# each compared with the same checkpoints' unprobed evaluation, paired by seed. How
# much history does the memory use (memory windows; memory_reset is the one-step
# window), and which part of the tool does the shape encoder use (regions, against
# cloud_resample)? scripts/point_importance.py adds PointNet's critical points per
# region for the PointNet arms.
ANALYSIS_MEMORY_PROBES = ("memory_window5", "memory_window10", "memory_window25",
                          "memory_window50", "memory_window100")  # fmt: skip
ANALYSIS_REGION_PROBES = ("cloud_resample", "cloud_head", "cloud_support", "cloud_tip",
                          "cloud_no_tip")  # fmt: skip
ANALYSIS_PROBES = {
    "memory_pointnet": ANALYSIS_MEMORY_PROBES + ANALYSIS_REGION_PROBES,
    "memory": ANALYSIS_MEMORY_PROBES,
    "pointnet64_xyz": ANALYSIS_REGION_PROBES,
}


# Protocol v7 (4 December, fixed before any v7 run): does a policy recognise its tool
# from the start posture? A tool too long for the standard posture starts with the
# mount raised just enough (mjlab_scene.start_posture), and the observed mount height
# then shows its length: in v6 the observation alone gave the tool length with R^2
# 0.66 at the first step. The start_shared probe starts every tool from one shared
# posture, raised so that every tool of POSTURE_PROBE_TOOLS clears the disk
# (scripts/shared_start_posture.py). A short tool then starts where only the longest
# probe tool normally does: a policy that reads the length from the start is misled
# most on the tools whose own start is the standard one, and the more the higher the
# shared start sits above a tool's own. The start is also unfamiliar to those tools:
# pointnet64_xyz, told the length by its point cloud and without memory to carry the
# start along, is the control (scripts/analyze_posture_probe.py).
POSTURE_PROBE = "start_shared"
POSTURE_ARMS = ANALYSIS_ARMS  # the three 256-tool arms, seeds 1-3
POSTURE_PROBE_TOOLS = SCALING_TEST_TOOLS + ANALYSIS_TOOLS
# Success under the probe on the 48 test tools (EVALUATION_PATHS_PER_TYPE paths),
# paired by seed with v5's normal evaluation of the same checkpoints.
POSTURE_EVAL_TOOLS = SCALING_TEST_TOOLS
# Hidden states of memory under the probe on the analysis tools (ANALYSIS_PATHS_PER_TYPE
# paths, ANALYSIS_HIDDEN_EPISODES saved), against v6's normal run: with every start
# alike, the observation no longer shows the tool at the first step.
POSTURE_HIDDEN_ARM = "memory"
POSTURE_HIDDEN_TOOLS = ANALYSIS_TOOLS

# Protocol v8 (4 December, after v7's results): v7's shared start sat 15.9 cm above the
# standard posture, beyond every training start (at most 13.1 cm), and the control
# lost about as much as the memory policy, so the unfamiliar start, not the misread
# length, drove the losses. The start_shared_in_range probe raises the shared start no
# higher than any training tool starts (scripts/shared_start_posture.py
# --within-training): only the probe tools whose own lift is within that range set
# it, and the others are not evaluated. Same arms, tools, paths and analyses as v7.
POSTURE_IN_RANGE_PROBE = "start_shared_in_range"

# Protocol v9 (5 December, after v8's results, fixed before any v9 run): under the
# in-range shared start, memory lost 16.6 points beyond the control [-28.8, -5.7], but
# about as much on tools whose own start is raised as on the others (rank correlation
# with the extra lift -0.23, p = 0.12), so v8 cannot tell reading the length from the
# start height apart from a general sensitivity to any unfamiliar start. Each tool
# whose own start is the standard posture now starts with the mount raised by 3, 6 or
# 9 cm (start_raise<k>), or moved back by as much at the same height (start_back<k>),
# orientation kept. The two directions are as far from the usual start, but only the
# height went with the tool in training (a longer tool starts higher). Every raised
# start stays below the highest training start (13.1 cm). Same three 256-tool arms
# and seeds, protocol paths, paired by seed with v5's normal evaluation; the control
# is pointnet64_xyz (scripts/analyze_offset_probe.py).
OFFSET_PROBES = tuple(f"start_{d}{k}" for d in ("raise", "back") for k in (3, 6, 9))
OFFSET_ARMS = ANALYSIS_ARMS
# The test tools whose own start is the standard posture (validate_start passes; 30 of
# POSTURE_EVAL_TOOLS, as in v8's shared-start JSON; checked by tests/test_multi_tool.py).
OFFSET_EVAL_TOOLS = (
    200,
    201,
    203,
    206,
    207,
    300,
    302,
    303,
    304,
    305,
    306,
    307,
    404,
    406,
    407,
    410,
    413,
    414,
    415,
    501,
    502,
    503,
    504,
    505,
    506,
    507,
    600,
    603,
    604,
    606,
)


# Protocol v11 (6 December, after v10's results, fixed before any v11 run): push other
# objects. Every policy observes only the object's centre (distance from the mount and to
# the goal, velocity), so a different object can be noticed only through how it moves.
# Nine object probes (probes.OBJECTS; one property changed each, all 3 cm tall and
# resting flat), in three groups: size (disk radius 2 and 4 cm), physics (50 g, 300 g,
# friction 0.4 and 1.5 against floor and tool) and shape (square, 2:1 rectangle and
# hexagonal prism of the disk's footprint area). Arms: the three 256-tool policies of
# v5/v6 and v10's best (critic + curriculum on the stretched bank), seeds 1-3, final
# checkpoints, on all 48 test tools with the protocol paths; the normal evaluations
# are the existing ones (v5, v10). Tools whose start would touch a larger object are
# not evaluated under that probe (scripts/analyze_object_probe.py compares on the
# tools evaluated under it).
OBJECT_PROBE_NAMES = (
    "object_disk_small", "object_disk_large", "object_light", "object_heavy",
    "object_slippery", "object_grippy", "object_square", "object_rectangle", "object_hexagon",
)  # fmt: skip
# Arm label: run-name setting without date, hash and seed.
OBJECT_ARMS = {
    "memory_pointnet": "path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256",
    "pointnet64_xyz": "path_limit_cs0.5_geo_pointnet64_xyz_ent0.002_tools256",
    "memory": "path_limit_cs0.5_lstm_ent0.002_tools256",
    "memory_pointnet, stretched, critic+curriculum": (
        "stretch_path_limit_cs0.5_pc_tc_geo_lstm_pointnet64_xyz_ent0.002_tools256"
    ),
}
OBJECT_SEEDS = SCALING_SEEDS
OBJECT_EVAL_TOOLS = SCALING_TEST_TOOLS
# The memory question: memory_pointnet's change minus the shape-only control's.
OBJECT_MEMORY_PAIR = ("memory_pointnet", "pointnet64_xyz")


# Protocol v12 (6 December, fixed before any v12 run): how far do the policies get with
# tools unlike the training ones? Evaluation only. Every training and test tool so far
# is one support with one head, and only the head family changed. Families (seed ranges
# of 100 from NOVEL_FIRST_SEEDS): "control" is the training generator, "ring", "rake",
# "notch" and "star" put a new head on its supports, "two_arms", "side_arm" and "loop"
# have another structure (novel_tools.generate_structure), and "everyday" holds twelve
# hand-modelled tools (novel_tools.EVERYDAY).
NOVEL_FAMILIES = ("control", *NOVEL_SHAPES, *STRUCTURES, "everyday")
NOVEL_FIRST_SEEDS = {family: 7000 + 100 * i for i, family in enumerate(NOVEL_FAMILIES)}
NOVEL_PER_FAMILY = {f: {"control": 8, "everyday": 12}.get(f, 4) for f in NOVEL_FAMILIES}
# The first seeds of each family that pass the policy-free screen (a start posture and a
# scripted push; scripts/novel_tool_bank.py lists them).
NOVEL_TOOLS = {
    family: tuple(range(NOVEL_FIRST_SEEDS[family], NOVEL_FIRST_SEEDS[family] + count))
    for family, count in NOVEL_PER_FAMILY.items()
}
NOVEL_GROUPS = {
    "Control": NOVEL_TOOLS["control"],
    "New heads": sum((NOVEL_TOOLS[f] for f in NOVEL_SHAPES), ()),
    "New structure": sum((NOVEL_TOOLS[f] for f in STRUCTURES), ()),
    "Everyday tools": NOVEL_TOOLS["everyday"],
}
NOVEL_EVAL_TOOLS = sum(NOVEL_GROUPS.values(), ())
# Arm label: run-name setting without date, hash and seed. "stretched" is the run v10's
# best policy improves on (same bank and network).
NOVEL_ARMS = {
    "v10 best": "stretch_path_limit_cs0.5_pc_tc_geo_lstm_pointnet64_xyz_ent0.002_tools256",
    "stretched": "stretch_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256",
    "pointnet64_xyz": "path_limit_cs0.5_geo_pointnet64_xyz_ent0.002_tools256",
    "memory": "path_limit_cs0.5_lstm_ent0.002_tools256",
}
NOVEL_SEEDS = SCALING_SEEDS
# Does v10's gain hold on tools unlike the training ones (all groups but the control)?
NOVEL_COMPARISON = ("v10 best", "stretched")


# Protocol v13 (8 December, fixed before any v13 run): train on disks that differ from
# world to world. The recipe is v10's best (stretched 256-tool bank, privileged critic,
# tolerance curriculum) plus --vary-objects: each world keeps one disk for the run, with
# radius 2-4 cm, mass 50-300 g and friction 0.4-1.5 with the floor and with the tool
# (object_variation.ObjectRanges; the ends are v11's size and physics probes). The actor
# is not told the disk, the critic is. Two policies, seeds 1-3: with memory
# (lstm_pointnet64_xyz) and without (pointnet64_xyz). Final checkpoints, all 48 test
# tools, the protocol paths, normally and under v11's nine object probes. "one disk" is
# v10's best with its existing evaluations (v10, v11).
VARIED_ARMS = {
    "varied, memory": "stretch_path_limit_cs0.5_pc_tc_vo_geo_lstm_pointnet64_xyz_ent0.002_tools256",
    "varied, no memory": "stretch_path_limit_cs0.5_pc_tc_vo_geo_pointnet64_xyz_ent0.002_tools256",
    "one disk": "stretch_path_limit_cs0.5_pc_tc_geo_lstm_pointnet64_xyz_ent0.002_tools256",
}
VARIED_SEEDS = SCALING_SEEDS
VARIED_EVAL_TOOLS = SCALING_TEST_TOOLS
# The probes inside the training ranges (their ends) and the shapes no policy trained on.
VARIED_PROBE_SETS = {"seen kinds": OBJECT_PROBE_NAMES[:6], "new shapes": OBJECT_PROBE_NAMES[6:]}
# Planned comparisons: does varied training help (success per probe set and on the
# standard disk), and does memory help with an object that is not announced? A contrast
# weights the arms' mean over seeds of one measure: the "success", or its "change" from the
# standard disk. A fixed read-out is a contrast whose 95 % interval lies above or below zero
# in one condition (scripts/analyze_varied_objects.py; OBJECT_STUDIES below).
VARIED_CONTRASTS = {
    "varied training, with memory": ("success", {"varied, memory": 1, "one disk": -1}),
    "memory, varied disks": ("change", {"varied, memory": 1, "varied, no memory": -1}),
}
VARIED_READ_OUTS = {
    "helps on seen kinds": ("varied training, with memory", "seen kinds", "above"),
    "carries over to new shapes": ("varied training, with memory", "new shapes", "above"),
    "costs on the standard disk": ("varied training, with memory", "standard disk", "below"),
    "memory helps with an unannounced object": ("memory, varied disks", "seen kinds", "above"),
}


# Protocol v14 (8 December, fixed before any v14 run): follow other kinds of path.
# Evaluation only. Every policy trained and was evaluated on one family of paths: ahead
# of the robot, 12-16 cm long, straight or with one bend of 3.5-4.5 cm. paths.NEW_PATHS
# changes one thing at a time, starting from the same evaluation paths
# (EVALUATION_PATH_SEED, EVALUATION_PATHS_PER_TYPE per kind). v10's best policy, seeds
# 1-3, final checkpoints, all 48 test tools; its normal evaluations are the existing ones.
NEW_PATH_ARM = VARIED_ARMS["one disk"]
NEW_PATH_SEEDS = SCALING_SEEDS
NEW_PATH_EVAL_TOOLS = SCALING_TEST_TOOLS
# A kind of path is a weakness if the policy loses at least this much success on it,
# compared with the kind it was made from, and the 95 % interval lies below zero.
NEW_PATH_WEAKNESS = 0.10


# Protocol v15 (8 December, fixed before any v13 result): the policy v13 has no counterpart
# for, and more seeds for its main comparison. "one disk, no memory" is v13's policy without
# memory trained on the standard disk only (seeds 1-3), so that v13's two changes, varied
# disks and memory, are crossed. "varied, memory" and "one disk" get seeds 4 and 5. Evaluated
# as in v13. v13's read-outs stay as they are on seeds 1-3; where v15 asks the same question
# with five seeds, v15's answer is the one that counts.
MORE_SEEDS_ARMS = VARIED_ARMS | {
    "one disk, no memory": "stretch_path_limit_cs0.5_pc_tc_geo_pointnet64_xyz_ent0.002_tools256",
}
MORE_SEEDS = {
    "varied, memory": (1, 2, 3, 4, 5),
    "varied, no memory": (1, 2, 3),
    "one disk": (1, 2, 3, 4, 5),
    "one disk, no memory": (1, 2, 3),
}
MORE_SEEDS_CONTRASTS = VARIED_CONTRASTS | {
    "varied training, without memory": (
        "success", {"varied, no memory": 1, "one disk, no memory": -1}
    ),
    "memory, one disk": ("change", {"one disk": 1, "one disk, no memory": -1}),
    "what varied training adds to memory": (
        "change",
        {"varied, memory": 1, "varied, no memory": -1, "one disk": -1, "one disk, no memory": 1},
    ),
}  # fmt: skip
MORE_SEEDS_READ_OUTS = VARIED_READ_OUTS | {
    "helps on seen kinds without memory": (
        "varied training, without memory", "seen kinds", "above"
    ),
    "varied training makes memory worth more": (
        "what varied training adds to memory", "seen kinds", "above"
    ),
}  # fmt: skip


# Protocol v16 (8 December, after v14's results, fixed before any v16 run): train on varied
# paths (paths.VARIED_PATHS, --vary-paths): straight paths up to 90 degrees to either side,
# curves up to 45 degrees, 12-22 cm long, bends of 3.5-6.5 cm. Two arms of v10's best recipe,
# seeds 1-3: varied paths with the standard disk, and varied paths with v13's varied disks.
# Final checkpoints, all 48 test tools, on the protocol paths and v14's new paths; the arm
# with varied disks also under v11's object probes.
VARIED_PATH_ARMS = {
    "varied paths": "stretch_path_limit_cs0.5_pc_tc_vp_geo_lstm_pointnet64_xyz_ent0.002_tools256",
    "varied disks and paths": (
        "stretch_path_limit_cs0.5_pc_tc_vo_vp_geo_lstm_pointnet64_xyz_ent0.002_tools256"
    ),
    "one path family": NEW_PATH_ARM,
}
VARIED_PATH_SEEDS = SCALING_SEEDS
VARIED_PATH_EVAL_TOOLS = SCALING_TEST_TOOLS
# v14's kinds inside the training ranges, and the one no policy trained on.
VARIED_PATH_SETS = {
    "protocol paths": ("straight", "curve"),
    "trained kinds": ("turned_45", "turned_90", "long_straight", "long_curve", "sharp_curve"),
    "S-curves": ("s_curve",),
}
# First minus second arm. A read-out is one difference whose 95 % interval (seeds and tools
# resampled) lies above or below zero on one set. v14's rule for a weakness is applied to
# each arm as well.
VARIED_PATH_COMPARISONS = {
    "varied paths": ("varied paths", "one path family"),
    "varied disks and paths": ("varied disks and paths", "one path family"),
    "disks on top of paths": ("varied disks and paths", "varied paths"),
}
VARIED_PATH_READ_OUTS = {
    "varied paths help on the trained kinds": ("varied paths", "trained kinds", "above"),
    "varied paths carry over to S-curves": ("varied paths", "S-curves", "above"),
    "varied paths cost on the protocol paths": ("varied paths", "protocol paths", "below"),
    "adding varied disks costs on the trained kinds": (
        "disks on top of paths", "trained kinds", "below"
    ),
}  # fmt: skip
# Does the policy trained on both keep what varied disks alone give?
BOTH_ARMS = {
    "varied disks and paths": VARIED_PATH_ARMS["varied disks and paths"],
    "varied, memory": VARIED_ARMS["varied, memory"],
    "one disk": VARIED_ARMS["one disk"],
}
BOTH_CONTRASTS = {
    "both against one disk": ("success", {"varied disks and paths": 1, "one disk": -1}),
    "both against varied disks": ("success", {"varied disks and paths": 1, "varied, memory": -1}),
}
BOTH_READ_OUTS = {
    "both help on seen kinds": ("both against one disk", "seen kinds", "above"),
    "adding varied paths costs on seen kinds": ("both against varied disks", "seen kinds", "below"),
}

# scripts/analyze_varied_objects.py --study
OBJECT_STUDIES = {
    "v13": {
        "arms": VARIED_ARMS,
        "seeds": {arm: VARIED_SEEDS for arm in VARIED_ARMS},
        "contrasts": VARIED_CONTRASTS,
        "read_outs": VARIED_READ_OUTS,
    },
    "v15": {
        "arms": MORE_SEEDS_ARMS,
        "seeds": MORE_SEEDS,
        "contrasts": MORE_SEEDS_CONTRASTS,
        "read_outs": MORE_SEEDS_READ_OUTS,
    },
    "v16": {
        "arms": BOTH_ARMS,
        "seeds": {arm: VARIED_PATH_SEEDS for arm in BOTH_ARMS},
        "contrasts": BOTH_CONTRASTS,
        "read_outs": BOTH_READ_OUTS,
    },
}


def novel_tool(seed: int) -> Tool:
    """Build a protocol v12 tool; the seed's range of 100 gives the family."""
    family = NOVEL_FAMILIES[(seed - 7000) // 100]
    if family == "control":
        return generate(seed)
    if family in NOVEL_SHAPES:
        return generate(seed, GeneratorConfig(heads=(family,)))
    if family in STRUCTURES:
        return generate_structure(seed, family)
    return everyday_tool(seed, EVERYDAY[seed - NOVEL_FIRST_SEEDS["everyday"]])


def is_novel(seed: int) -> bool:
    return 7000 <= seed < 7000 + 100 * len(NOVEL_FAMILIES)


def scaling_starts_per_tool(tools: int) -> int:
    """Contact starts recorded per tool for a bank of ``tools`` tools."""
    if SCALING_STARTS_TOTAL % tools:
        raise ValueError(f"{tools} tools do not split {SCALING_STARTS_TOTAL} starts evenly")
    return SCALING_STARTS_TOTAL // tools


# Go/no-go check before the full study: blind and geometry, these seeds, on the
# training tools.
GO_SEEDS = (1, 2, 3)
GO_MIN_TRAINING_SUCCESS = 0.5
GO_MAX_STALLED = 1


def protocol_tool(seed: int) -> Tool:
    """Build a protocol tool by seed.

    Unseen-family seeds 300-307 use ``UNSEEN_SHAPES``, the confirmation's 500-507
    hammers or hooks (``CONFIRMATION_UNSEEN_HEADS``), its new family (600-607)
    ``CONFIRMATION_SHAPES``, protocol v12's seeds 7000-7899 ``novel_tool``, every other
    seed the default generator.
    """
    if is_novel(seed):
        return novel_tool(seed)
    if seed in UNSEEN_FAMILY_TOOLS:
        return generate(seed, GeneratorConfig(heads=UNSEEN_SHAPES))
    if seed in CONFIRMATION_UNSEEN_HEADS:
        return generate(seed, GeneratorConfig(heads=CONFIRMATION_UNSEEN_HEADS[seed]))
    if seed in CONFIRMATION_NEW_FAMILY_TOOLS:
        return generate(seed, GeneratorConfig(heads=CONFIRMATION_SHAPES))
    return generate(seed)


def check_training_tools(seeds) -> None:
    """Refuse held-out, unseen-family, confirmation, analysis or v12 tools in training data."""
    reserved = set(HELD_OUT_TOOLS) | set(UNSEEN_FAMILY_TOOLS) | set(ANALYSIS_TOOLS)
    for members in CONFIRMATION_TOOL_SETS.values():
        reserved |= set(members)
    leaked = sorted(s for s in set(seeds) if s in reserved or is_novel(s))
    if leaked:
        raise ValueError(
            f"Tools {leaked} are held out for evaluation (protocol v{PROTOCOL_VERSION})"
        )
