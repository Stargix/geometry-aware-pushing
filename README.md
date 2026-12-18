# Geometry-Aware Pushing

Can one robot policy push an object with end-effectors whose shapes it has not seen during training?

<table>
  <tr>
    <td><img src="assets/panda-scene.png" alt="Panda robot pushing a disk along a target path" width="400"></td>
    <td><img src="assets/end-effector-examples.png" alt="Examples of procedurally generated end-effectors" width="400"></td>
  </tr>
</table>

*Concept visualization rendered in MuJoCo; these are not policy rollouts.*

This repository contains the procedural tool generator, multi-tool PPO training of a simulated Panda (MuJoCo Warp via mjlab), and a versioned evaluation protocol that compares policies told the tool's shape, policies that infer it from the interaction (memory), and policies with both.

**Main result so far.** Success on 48 test tools never used in training rose from 59 % (memory plus shape, 16 training tools) to 89 % (256 training tools including longer ones, a better-informed critic and a tolerance curriculum). On 40 tools unlike the training ones the same policy reaches 87 %. Everything is in simulation; no policy has run on a real robot. The details are in the study results below, one section per protocol, and in the interactive lecture (`lecture/geometry-aware-pushing-lecture.html`).

## Setup

Use Python 3.11 or later in a fresh environment:

```bash
conda create -n geometry-pushing python=3.11 -y
conda activate geometry-pushing
python -m pip install -e '.[dev]'
python -m pytest
```

This setup installs CPU MuJoCo and the geometry tools. For GPU work, use an
existing mjlab environment on Linux or WSL and install this project in that
environment with `python -m pip install -e .`. A single-tool parallel smoke
test has been checked with Python 3.12, mjlab 1.6.0, MuJoCo 3.11.0 and
MuJoCo Warp 3.11.0. A fresh mjlab installation is not yet specified or tested.

MuJoCo and trimesh are pinned to the versions verified with the geometry tests.
The current test suite detected a connectivity discrepancy with MuJoCo 3.17 and
trimesh 5.2; compatibility with either update needs investigation before changing
the pins. Other dependencies are not locked, so this is not a fully reproducible
research environment yet.

## Generate and inspect tools

```bash
geometry-pushing sample --seed 100 --count 12 --points 1024 --out outputs/example
geometry-pushing splits --out outputs/splits --train-count 64 --seen-count 24 --unseen-count 24
geometry-pushing gallery outputs/example
geometry-pushing view --design outputs/example/seed_000100/design.json
```

The gallery uses MuJoCo rendering; headless Linux requires EGL support. The viewer requires a graphical display. The generator refuses to overwrite an existing asset bank. Generated files are ignored by Git.

`geometry-pushing splits` exports reproducible `train`, `test_seen`, and `test_unseen` tool banks with `splits_manifest.json`. `train` and `test_seen` draw from the 12 default `COMPOSED_SHAPES` families (preserving all existing tool seeds and digests), while `test_unseen` draws exclusively from the held-out `UNSEEN_SHAPES` families (`hammer` and `hook`).

Each tool includes `design.json`, `tool.xml`, `scene.xml`, `surface.npz` and `validation.json`. The point cloud is expressed in the mounting frame, in metres; local +Z points away from the flange. `tool.xml` contains a single rigid body with compound collision geometry. Seeds are reproducible for a given code version and configuration; save the generated designs and commit hash for experiments.

`surface.npz` contains `points`, `normals`, and `part_ids`. The IDs index the
ordered design parts excluding the mount, not MuJoCo geometry IDs. Surfaces are
tessellated approximations. Generation rejects disconnected components and can
resample; this requires compiling a MuJoCo model and has not been benchmarked
for large asset banks. Changes to the generator may change designs for a seed.

The generator samples independently parameterized supports and contact shapes.
Designs made with the older `legacy` or `coherent` generators are not supported.

## Scope and next steps

The study covers a Panda with a fixed low-level controller that pushes one object along straight and curved paths, with tools that differ in geometry only. The training and test tools are fixed in `src/effector_geometry/protocol.py` before the runs that use them; a new random seed alone does not establish out-of-distribution generalization, so the later test sets add head families and structures that the training generator never makes.

Open points: training with varied objects (a smaller or a slippery disk costs 11-26 points) and varied paths (a path turned 45 degrees costs 34 points, and 90 degrees fails almost always), varied start postures, more training seeds (most results from protocol v5 on rest on three), and a real arm.

Geometry validation checks compilation and structural properties, not reachability, pushing feasibility or learning. Compound collision pieces can overlap at joints, so computed mass and inertia are approximate.

## Panda integration and profiling

`effector_geometry.panda.panda_model(panda_xml, tool)` builds a MuJoCo scene
with a generated tool mounted on the Panda no-hand attachment and a free disk.
Pass the path to `panda_nohand.xml` from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda); the Panda meshes are
not bundled. This creates a scene, not a pushing task or a controller. The Panda
home keyframe is removed because the disk adds a free joint; initialize robot
joint positions and controls explicitly before any dynamic experiment.

Measure geometry generation and surface sampling in the geometry environment:

```bash
python scripts/benchmark_geometry.py --count 12 --points 1024
```

For an mjlab installation, install this package in that environment and run
`python scripts/check_mjlab.py --panda-xml /path/to/panda_nohand.xml`. The smoke
test uses the same tool in every world and checks only finite positions. It does
not test multiple tool shapes, pushing, contact fidelity, or training. On the
tested mjlab installation, MuJoCo Warp warns that some cylinder-cylinder and
cylinder-mesh collision pairs generate at most one contact point. This must be
investigated against native MuJoCo before interpreting pushing results.

For development of an mjlab task, `effector_geometry.mjlab_scene` also provides
separate Panda and disk specifications. Run `scripts/check_mjlab_entities.py`
with the same `--panda-xml` argument to step them as separate entities. This is
an initialization smoke test, not a pushing task or an RL environment.

## Single-tool baseline

The baseline uses mjlab 1.6.0 and its RSL-RL integration on Linux or WSL with a
CUDA GPU. Install this repository in the same environment as mjlab and obtain
`panda_nohand.xml` and its meshes from MuJoCo Menagerie. The following commands
use an environment where mjlab is already installed. The setup has been tested
with Python 3.12, MuJoCo 3.11.0 and MuJoCo Warp 3.11.0. See the
[mjlab installation instructions](https://github.com/mujocolab/mjlab/tree/v1.6.0)
for a new environment.

```bash
python -m pip install 'mjlab==1.6.0'
python -m pip install -e .
python scripts/check_contacts.py --panda-xml /path/to/franka_emika_panda/panda_nohand.xml
python scripts/check_push.py --panda-xml /path/to/franka_emika_panda/panda_nohand.xml
python scripts/train_pushing.py --panda-xml /path/to/franka_emika_panda/panda_nohand.xml --num-envs 128 --iterations 1000
python scripts/evaluate_pushing.py --panda-xml /path/to/franka_emika_panda/panda_nohand.xml --checkpoint outputs/runs/panda_pushing/RUN/model_999.pt
```

To continue a run, pass its checkpoint with `--resume` and specify how many
additional iterations to run with `--iterations`. Use the same tool seed and
environment settings as the original run.

One tested PPO run used seed 7, 512 environments and 400 iterations, then
resumed the final checkpoint twice for another 400 iterations each. Keep all
run directories and the tool design together to reproduce the sequence. This
configuration was tested with one generated sphere and point goals only.
For that run, evaluating checkpoint `model_1100.pt` with
`--clip-actions 0.7` limits actions at inference time; training used the default
limit of 1.0. Record this setting when comparing results.

The default tool uses generator seed 15 and starts from a fixed posture chosen
for that tool. The task rejects tools intersecting the floor or a conservative
box enclosing the complete disk reset area at that posture. This can reject a
feasible tool, and does not check tool reachability or collisions during motion.
Training saves checkpoints and settings
under `outputs/runs`; evaluation defaults to another random seed and reports
final disk error, displacement, and the proportion within 2 cm of the goal at
less than 2 cm/s, upright and with its centre near the tabletop.
Omitting `--checkpoint` evaluates random actions. Pass the
same `--tool-seed` used for training when evaluating a different tool.
Alternatively, pass `--design path/to/design.json` to training and evaluation
to use a previously saved design. Training saves the exact design under
`outputs/designs` and includes its digest in the run name. Keep this file with
the run artifacts.

`check_contacts.py` applies the same fixed 1.2 s horizontal pusher motion to a
disk in native MuJoCo and MuJoCo Warp. It reports the final disk-position
difference, maximum simultaneous tool-disk contacts, and the number of steps
with contact. The representative pushers are a sphere, a vertical cylinder,
and a 6 cm convex mesh cube. With `--panda-xml`, it also compares the same
open-loop joint-reference sequence on the Panda using a generated mesh-prism
tool (`--panda-tool-seed 1`). These are controlled contact checks, not policy
evaluations.

On Linux/WSL with mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0 and
warp-lang 1.18.0, the fixed-sequence results were:

| Pusher against disk | Max contacts, native / Warp | Final disk-position difference |
| --- | ---: | ---: |
| Sphere | 1 / 1 | 5.5 mm |
| Cylinder | 5 / 1 | 67.0 mm |
| Convex mesh cube | 5 / 1 | 2.6 mm |
| Panda with generated mesh prism (seed 1) | 4 / 1 | 1.3 mm |

Warp warns that cylinder-cylinder and cylinder-mesh pairs may generate at most
one contact. The tests confirm that the cap occurs in these representative
scenes, while the final-state difference varies substantially by geometry and
trajectory. A small final difference in one run does not establish equivalent
contact dynamics. Validate each tool-object pair used in an experiment; do not
interpret these few deterministic checks as a general accuracy guarantee.

The policy controls relative position and orientation of the tool mount using
the mjlab differential IK controller and the Panda's XML joint actuators. Desired
orientation is limited to 0.35 radians from its reset pose. Desired height is
clamped using sampled tool points and a 2 cm floor margin. These are command
limits: actuator lag and unsampled geometry mean they do not guarantee collision
avoidance. They also limit yaw and are intended for the initial single-tool task.
The policy
observes robot state, mount pose, disk state and a goal. The approach reward uses
the nearest sampled surface point. The dense goal reward favours proximity and an
upright disk, while encouraging slow movement near the goal and velocity towards
the goal. The stable-goal reward and evaluation
use the same position, linear velocity, height and orientation thresholds. The training `episode_success` metric records
whether those thresholds were met at any point, while evaluation checks the final
state. The initial goal distribution is restricted to the positive X side of
the disk. This baseline has one tool shared by all parallel environments. It
does not establish generalization to unseen tools or sim-to-real transfer.
The scripted push is a physics sanity check with the default sphere, not a
demonstration of generalization. Inspect its per-goal results. PPO can solve
many sampled goals, but some episodes still push the disk far from the goal;
inspect the error distribution as well as success.
The contact results above are a reason to check the collision pairs selected for
each experiment before interpreting policy performance.

Saved designs from earlier versions of the composed generator can be loaded,
but their configuration is migrated and the resulting digest may differ. Keep
the original files and manifest when reproducing an older asset bank.

## Path-tracking baseline (issue #10)

`--task path` pushes the disk along a reference path that starts at its reset
position: a straight segment or a single-bend curve (`sin` profile, either
direction) of 12–16 cm, with curve offsets of 3.5–4.5 cm. Paired straight and
curved paths share start and end positions. The policy additionally observes
four look-ahead path points relative to the disk. Rewards favour new progress
along the path while near it, velocity along the path, small cross-track error,
and a stable finish after all checkpoints. The reward weights are initial values
and have not been tuned.

Success, computed separately from the reward in `effector_geometry.paths`,
requires checkpoints at 25/50/75/100 % of the path to be reached in order
(within 2.5 cm), a maximum cross-track error of 2.5 cm over the episode, and the
existing stable finish at the endpoint held for 0.3 s. Success is latched;
an episode that times out without it fails. Freeze these settings and the path
ranges before PPO training.

```bash
python scripts/make_path_scenarios.py --seed 1001 --count 32 --out outputs/scenarios/path_eval.json
python scripts/check_path_push.py --panda-xml /path/to/panda_nohand.xml --scenarios outputs/scenarios/path_eval.json
python scripts/train_pushing.py --task path --panda-xml /path/to/panda_nohand.xml --num-envs 1024 --seed 1
python scripts/evaluate_path.py --panda-xml /path/to/panda_nohand.xml --scenarios outputs/scenarios/path_eval.json --checkpoint outputs/runs/panda_pushing/RUN/model_999.pt --out outputs/eval/path_seed1
```

`check_path_push.py` runs a scripted controller on the first 16 scenarios of
each family. It also scores two negative controls offline, which must fail: a
stationary disk, and the straight-path traces scored against the curves with
the same endpoints. Use evaluation scenario seeds that are never used for
training, and evaluate every training seed on the same scenario file. The
scripted controller's look-ahead, pull toward the path, speed and repositioning
angle accept several values; all combinations then run in one simulation and
are compared in a table (`run.sh sweep` on UCloud) instead of applying the
gate. Failed cases report where the disk was furthest off the path and, for
curves, whether it cut inside the bend. The path geometry and success rule are
unit-tested. On a first UCloud run, the original controller passed 15/16
straight paths but only 3/16 curves, all failing on cross-track error
(2.5–3.6 cm) with accurate endpoints; the revised controller passed 16/16
on both.

Evaluation is not repeatable episode by episode on the GPU: re-running the
same checkpoint on the same scenarios gives identical traces until first
contact, then rounding-level differences that pushing amplifies. With 32
paths per type, sampling noise alone is about ±8 points on a 75 % success
rate. Compare training settings over several seeds on a larger frozen set
(for example 128 paths per type) with `summarize_path_evals.py`, which
groups evaluations by run setting and evaluation action limit and reports
success mean ± sd over seeds:

```bash
python scripts/summarize_path_evals.py outputs/eval/*/ --scenarios path_eval_seed2002_n128.json
```

Most PPO failures miss the 2.5 cm cross-track rule by less than 1 cm. Training
with `--path-reward limit` adds terms aimed at that rule: a per-step penalty
rising steeply from 2 cm, a cost for each new episode maximum of the
cross-track error above 1.5 cm, a one-time success bonus, and termination
beyond 3.5 cm. The one-time terms are expressed in episode-return units. Their
weights are initial values and have not been tuned. Evaluation always uses the
base task, so no evaluation episode ends early.

With the limit reward, most remaining failures were "no stable finish": the
disk passed the last checkpoint (within 2.5 cm of the end) and came to rest
2.0-2.2 cm short, just outside the 2 cm stable-finish radius. The base finish
reward barely changes over that range and penalizes motion near the goal.
The other failures were brief mid-path excursions to 2.5-3.3 cm, and one seed
in five never learned to push: it approached the disk but never reached the
first checkpoint. `--path-reward limit3` addresses all three:

- a finish term, active after the last checkpoint, that rises linearly from 0
  at 2.5 cm to 1 at the end point, with no speed penalty;
- the limit terms with a 5 mm training margin: the steep penalty starts at
  1.5 cm and reaches 1 at 2.0 cm, and the worst-error cost starts at 1.0 cm;
- a pushing term: tool proximity to the disk, times how well the tool-to-disk
  direction matches the path direction, times the disk's forward speed along
  the path. It pays nothing for holding a pose; an earlier version
  (`limit2`) did, and its policies learned to sit behind the disk without
  pushing.

Over 10 seeds each, `limit3` (1500 iterations) matched `limit` (1000) on the
seeds that learned: about 96 % straight and 95 % curve success. The finish term
halved "no stable finish" failures; the margin did not reduce cross-track
failures; and in both settings one seed in ten failed to learn the task. The
`limit3` one learned straight paths, which all start along +x, and stopped
exploring before it learned curves, which start 30-50 degrees off that axis.
Training had no bends in between. `--path-reward limit4` keeps the limit terms
(without the margin) and the finish term, and samples training bends of
0-4.5 cm with 75 % curves instead of 3.5-4.5 cm with 50 %. Evaluation keeps the
frozen 3.5-4.5 cm scenarios.

`limit4` did not help (job 12, 10 seeds, 1500 iterations): 84.7 % straight and
80.7 % curve success, against 86.6 % and 85.0 % for `limit`. One seed again
never learned to push, and three more found pushing only after 800-1200
iterations. Under every reward tried, about one seed in ten fails to discover
pushing at all, so the remaining problem is exploration, not the reward.

Contact starts address it directly. `scripts/make_contact_starts.py` runs the
scripted controller's approach on sampled training paths (seed 3003, never an
evaluation seed) and records the arm state once the tool sits 3 mm behind the
disk, facing the start of the path, without touching it. Each start keeps its
path and the tool digest. Training with `--contact-starts FILE` then begins a
share of episodes (`--contact-start-probability`, default 0.5) from these
states, on their paths; the rest start from the fixed arm pose as before. The
method stays plain PPO with an unchanged reward, and evaluation always starts
from the fixed pose. Training success (`Metrics/goal/path_success`) mixes both
start types; `Metrics/goal/contact_start` shows the share. Run names get
`cs<probability>_`.

With contact starts every seed learned (job 16: `limit` reward, share 0.5,
entropy 0.002, 1000 iterations, 10 seeds). On the frozen 128-path set (seed
2002), success was 96.5 ± 2.3 % on straight paths and 95.7 ± 2.6 % on curves,
with no seed below 91 %:

| Training setting (10 seeds each) | Straight | Curve | Worst seed | Stalled seeds |
| --- | --- | --- | --- | --- |
| `limit`, 1000 iterations | 86.6 ± 30.5 % | 85.0 ± 30.7 % | 0 % | 1 |
| `limit3`, 1500 iterations | 96.0 ± 4.2 % | 85.6 ± 30.4 % | 0 % (curves) | 1 |
| `limit4`, 1500 iterations | 84.7 ± 30.1 % | 80.7 ± 29.3 % | 0 % | 1 |
| `limit` + contact starts, 1000 iterations | 96.5 ± 2.3 % | 95.7 ± 2.6 % | 91 % | 0 |

The `limit` seeds that learned reached about the same level (96.3 % and
94.4 %), so contact starts remove the failed seeds rather than improve the good
ones. Every seed first passed half of its checkpoints between iterations 201
and 408; without contact starts this ranged from about 180 to never. Of the
2560 evaluation episodes, 106 failed: 79 on a brief cross-track excursion
(median 3.0 cm), 13 without a stable finish and 14 on a missed checkpoint.
This setting is the single-tool baseline for issue #10:

```bash
CONTACT_STARTS=0.5 PATH_REWARD=limit ENTROPY_COEF=0.002 ITERATIONS=1000 \
    SEEDS="1 2 3 4 5 6 7 8 9 10" bash deploy/ucloud/run.sh train
EVAL_SEED=2002 EVAL_COUNT=128 bash deploy/ucloud/run.sh evaluate \
    outputs/runs/panda_pushing/*_path_limit_cs0.5_*/model_999.pt
EVAL_SEED=2002 EVAL_COUNT=128 bash deploy/ucloud/run.sh summarize
```

The contact starts are recorded for one tool (the file stores its digest and
training refuses another), so each new tool design needs its own starts file.

### Preparing multi-tool training

The contact-start generator works for any tool shape: it uses the tool's
sampled surface points instead of a spherical head. It places the
forward-most point 1 cm behind the disk rim, lowers the tool to the floor
margin, and then moves the forward-most point below the disk's top to the gap
behind the rim, on the path line. A start counts when the smallest distance
from any low point to the rim is 0-15 mm. For the job 16 sphere, the sampled
clearance matches the analytic one within 0.5 mm (unit-tested).

On UCloud (job 17), the generator gave 4090 of 4096 valid starts for tool 15 and
4096 of 4096 for tool 3 (a box). For tool 15 the starts match the job 16 ones
(same paths; median joint difference 0.001 rad). The close-in has 300 steps: a
long, bent tool (tool 1) saturates the wrist's 12 Nm limit and moves about 1 mm
per step.

Two checks sized the step to several tools (job 17, 1/7 of a B200):

- `scripts/check_tool_contacts.py` (`run.sh contacts`) pushes each generated
  tool, as a kinematic body in the start orientation, 12 cm into the disk along
  three directions (0 and ±40°) in native MuJoCo and MuJoCo Warp. On 8 tools,
  Warp kept one tool-disk contact where native MuJoCo had up to 5, yet 23 of 24
  pushes ended within 0.9 cm of each other (sphere: identical). The exception
  (9.4 cm) was a push where the disk slid off a polyhedron face; such unstable
  pushes diverge either way.
- `scripts/benchmark_training.py` (`run.sh benchmark`) measures simulation
  steps per second and GPU memory. One tool: 93 k steps/s at 1024 environments,
  266 k at 4096, 339 k at 8192 and 400 k at 16384 (8.6 of 22 GB); the slice is
  compute-bound. All 8 tools ran within 3 % of each other. Splitting 4096
  environments over 2, 4 or 8 processes (one tool each) lost 24, 51 and 77 % of
  the throughput, since processes on one GPU take turns, so several tools must
  share one batched simulation.

### Multi-tool training

`--tool-seeds` (`TRAIN_TOOLS` in `run.sh`) trains on several generated tools in
one batched simulation: the environments are split into equal blocks, one tool
each. It uses mjlab's per-world mesh variants, which let worlds differ in mesh
geoms (and their sizes, masses and inertias) while sharing everything else.
mjlab supports this only for floating-base entities, so
`effector_geometry.fixed_variants` applies it to the fixed-base Panda: each
variant is mocap-wrapped the way mjlab wraps any fixed-base entity, and the
rest is mjlab's own code (a pinned copy of one mjlab 1.6.0 function; recheck it
when upgrading mjlab). Because only meshes may differ, every tool part except
the shared mount is converted to a convex mesh (`mesh_parts`: boxes exactly,
spheres and ellipsoids as 642-vertex icospheres). Tool surface points for the
floor limit, the approach reward and the geometry observation are looked up per
world.

Each tool starts from its own posture: the standard one when it fits, otherwise
the mount is raised (orientation unchanged) until the tool clears the disk's
reset area by 5 mm. With this, all of the first 40 generated tools have a valid
start, instead of 65 %. `--geometry-obs` adds the tool's 64 surface points (mount
frame, sorted by height) to the observations: the geometry-aware policy. Without
it, the same task trains the geometry-blind comparison.

No dedicated geometry encoder (issue #5) was used: the 64 points (192 numbers)
are concatenated with the robot, disk and path observations and go straight into
the policy's MLP, which therefore learns its own shape features. The points are
sampled from each tool's surface with a fixed seed and sorted by height, so the
observation is the same at every step and consistent across tools. A dedicated
encoder (for example a shared per-point network with max pooling, which does not
depend on point order) was left out to keep the three policies of the protocol
identical apart from how they learn about the tool. It remains a candidate
explanation for one result: the geometry policy fits the 16 training tools best
but transfers worst to new ones, which is what a network that memorises 16 raw
point lists instead of learning general shape features would do. Testing that
needs a fourth policy under a new protocol version. Contact starts are
recorded per tool with `--mesh-parts`, and each world draws from its own tool's
starts. A multi-tool checkpoint is evaluated tool by tool (`EVAL_TOOLS`, with
`--mesh-parts`), and the summary groups results per evaluation tool.

Checked on the CPU with mjlab 1.6.0 (3 tools, 6 environments): each world gets
its tool's mesh, its mass (equal to a native compile of that tool within
0.1 g), its start posture and its geometry observation; empty mesh slots of
smaller tools never produce contacts; and starts, a two-iteration training run
with geometry observation and contact starts, evaluation on a held-out tool and
the summary all run end to end.

**Verification for all protocol tools (issue #4).** `scripts/check_tool_variants.py`
builds one batched model with all 24 protocol tools (one world each) and compares
every world's tool with a native MuJoCo compile of that tool alone: mass, centre
of mass and principal inertia of the tool body, and its collision geoms (count,
type, bounding radius, mesh vertex count, and bounding box in the body frame).
All 24 worlds match within 0.01 % (24 November, CPU). Comparing a world with the
wrong tool, or with the same tool with one part stretched by 1 %, fails the check.
The only geometry change is the deliberate conversion of parts to meshes
(`mesh_parts`), which applies to training and evaluation alike and whose effect
on contacts the contact check measured (see the protocol's simulation accuracy).
`tests/test_multi_tool.py` repeats the comparison for two tools, including the
88-piece scoop 104, whose mirrored pieces get differently signed mesh frames.

### Evaluation protocol (issue #2)

Version 2, fixed before any multi-tool result; the values live in
`effector_geometry/protocol.py`, which training, contact starts, `run.sh` and the
summary read. Change it only by a new version recorded here, never after looking
at held-out results. Version 1 compared a geometry-aware with a geometry-blind
policy only; the course feedback (meeting of 11 November) judged that answer
predictable, since being told the shape should help, and pointed to adaptation
methods (RMA, meta-learning, in-context learning). Version 2 asks the question
below instead; the tools, paths, seeds and metric of version 1 are unchanged.

**Question.** Can a pushing policy work out an unseen tool's shape from how the
disk reacts, or does it need to be told the shape, and for which tools does it
matter? The plain version of this, whether model-free RL generalizes to unseen
tools at all, is answered on the way by the policy that gets neither.

**Policies.** Three, differing only in how they can know the tool:

| Policy | Network | Tool information | Role |
| --- | --- | --- | --- |
| blind | feed-forward (`--policy mlp`) | none, current observation only | does plain model-free RL generalize? |
| memory | recurrent (`--policy lstm`, one 256-unit LSTM layer) | none, but sees the history of its motions and the disk's reactions | can it infer the tool from interaction (in-context adaptation)? |
| geometry | feed-forward | told the shape: 64 surface points in the mount frame (`--geometry-obs`) | what explicit knowledge gives |

Everything else is shared: the `limit` reward, contact starts with share 0.5
recorded per training tool, entropy 0.002, 16384 environments (1024 per tool) and
1000 PPO iterations (`TRAINING_ENVS`, `TRAINING_ITERATIONS`; set from the B200
benchmark before the first comparison run: job 16's 1000 updates with four times
the samples per update), training seeds 1-10, and resetting any world whose
physics diverges (`nan_reset`; a handful of worlds per run). An RMA policy (a teacher that sees the shape, and a student
that learns to estimate the teacher's shape encoding from history) is an optional
fourth policy if time allows; it would be added as version 3 before it is run.

**Tools.** Generated with the default generator configuration. Training tools:
seeds 100-115 (16 tools). Held-out tools: seeds 200-207 (8 tools). The ranges
were fixed by seed, not chosen by looking at the tools. Held-out tools are never
used for training, contact starts, tuning or checkpoint selection; training and
`make_contact_starts.py` refuse them. Both sets come from the same generator
distribution, so this mainly measures generalization to new instances of seen
kinds of tools; a new seed alone does not establish out-of-distribution
generalization. Three held-out tools lie outside the training range and are
named here as extrapolation cases: 202 is longer (30 cm; training at most 25 cm),
204 has the only head type absent from training (a prism) and is slightly longer
(25.7 cm), and 206 has the largest lever arm and tip offset (13 and 11 cm;
training at most 11 and 9 cm). They are the only held-out tools outside the
training tools' range on any descriptor (a test checks this). All tools are simulated with
their parts as convex meshes (`mesh_parts`), in training and evaluation alike.
`scripts/describe_tools.py` lists the shape descriptors of all 24 tools (pass `--include-unseen` to also list the 8 unseen-family tools).

**Protocol v3 extension (PointNet teacher, RMA student, and unseen families).** To test whether the 37-point generalization drop of the raw-point `geometry` MLP comes from memorizing ordered point lists—and whether supervised Rapid Motor Adaptation (RMA) beats end-to-end recurrent RL (`memory`)—Protocol v3 (`effector_geometry/protocol.py`, `effector_geometry/geometry_encoder.py`, `effector_geometry/rma.py`) adds:

- `--policy pointnet --geometry-obs` (Phase-1 teacher): appends `128 x 6` mount-frame surface positions and outward unit normals (`[x, y, z, nx, ny, nz]`) after the state terms and encodes them with `PointNetModel` (shared per-point MLP, LayerNorm, and symmetric max pooling to a 64-D shape embedding $z^*$ before the actor and critic MLPs). In training, every episode draws a new cloud for its tool: 128 of 1024 surface samples, with 2 mm Gaussian noise on the positions (`pushing_cfg(point_augmentation=True)`; actor and critic see the same draw). With one fixed cloud per tool, the 16 training tools would give only 16 distinct inputs, which a policy can use as tool labels; permutation invariance alone does not prevent that. Evaluation and RMA distillation use each tool's fixed canonical cloud;
- `scripts/train_rma_student.py` (`--policy rma` or `--policy rma_tcn`, Phase-2 student; `run.sh rma`): freezes the PointNet teacher's state normalizer and action MLP and trains an adaptation module $\hat{z}_t = \phi(s_{\le t})$ (`rma`: 256-unit LSTM matching `memory`; `rma_tcn`: 50-step 1D-TCN as in Kumar et al., 2021) via supervised MSE $\|\hat{z}_t - z^*\|_2^2$ on student rollouts with **zero** geometry input at test time (`evaluate_path.py` and `analyze_traces.py` also log $\|\hat{z}_t - z^*\|_2$ at $t=0$, pre-contact, and post-contact);
- `UNSEEN_FAMILY_TOOLS` (seeds `300-307`, `EVAL_TOOLS="300 301 302 303 304 305 306 307"` in `run.sh`): 8 out-of-distribution held-out tools generated from `UNSEEN_SHAPES` (`hammer` and `hook`), refused by `check_training_tools` and summarized separately as `on unseen-family tools`.

**Ablation of the PointNet result.** `pointnet` and the `geometry` MLP differ in four
ways at once: the encoder, 128 vs 64 points, the normals, and the per-episode
resampling of the points in training. `ABLATION_ARMS` in `effector_geometry/protocol.py`
adds three policies so that each of its four comparisons (`ABLATION_COMPARISONS`)
changes one of them:

- `geometry_aug` (`--geometry-obs --point-augmentation`, `POINT_AUGMENTATION=1` in
  `run.sh`; run names get `aug_`): the geometry MLP trained on 64 of 1024 surface
  samples drawn anew every episode, with the same noise, sorted by height; evaluated
  like `geometry` on the fixed cloud.
- `pointnet64_xyz` (`--policy pointnet64_xyz --geometry-obs`): the PointNet encoder on
  64 positions without normals, the same input as `geometry_aug`.
- `pointnet64` (`--policy pointnet64 --geometry-obs`): 64 positions with normals.

All three train and evaluate exactly like the other arms (same seeds, tools,
iterations and scenario set).

**Follow-up: memory with the shape, and RMA from the better teacher.**
`pointnet64_xyz` and `memory` generalize about equally well but fail on different
tools (see the results below). `FOLLOW_UP_ARMS` in `effector_geometry/protocol.py`
adds three policies, fixed before their runs, with the comparisons
`FOLLOW_UP_COMPARISONS`:

- `memory_pointnet` (`--policy lstm_pointnet64_xyz --geometry-obs`;
  `PointNetLSTMModel`): `memory`'s LSTM (256 units, one layer) reading the state
  and the `pointnet64_xyz` shape embedding each step, so it is told the shape
  and can infer from the interaction what the shape does not reveal. Like the
  other PointNet policies it trains on resampled clouds; the encoder is trained
  end to end through the LSTM.
- `rma_xyz` and `rma_tcn_xyz` (`run.sh rma` with `pointnet64_xyz` teachers,
  `RMA_POLICY=rma` or `rma_tcn`): the protocol v3 students, distilled from the
  better teacher. `train_rma_student.py` reads the teacher's policy from its run
  name (`--teacher-policy` overrides it), and its students' run names carry it
  (`_rma_pointnet64_xyz_`). As in protocol v3, each student takes its teacher's
  seed.

**Protocol v4: confirmation on new tools, and diagnostic probes** (2 December,
fixed before any result on these tools or probes). The held-out and
unseen-family tools have now guided two design decisions: the ablation picked
`pointnet64_xyz` and the follow-up `memory_pointnet` by their results there.
Version 4 changes nothing that was already fixed. It checks the follow-up's
claims on tools no decision has seen, and asks what `memory_pointnet` relies on.

*Confirmation tools* (`CONFIRMATION_TOOL_SETS`; refused for training like the
other test tools). New generator seeds, evaluated once:

- 400-415: 16 tools from the training distribution, twice the earlier held-out
  set. Ten of them lie outside the training tools' range on some descriptor
  (the training tools have no prism or plate heads, and 402 is 31 cm long); they
  are not singled out.
- 500-507: new hammers (500-503) and hooks (504-507). A free draw over both
  families gave seven hammers and one hook, so the family is fixed per seed.
- 600-607: a new family, `fork` (`CONFIRMATION_SHAPES`): a crossbar with two to
  four prongs and open gaps between them. It was added to the generator only now,
  so no policy, design decision or check has seen one.

The existing final checkpoints of `memory_pointnet`, `memory` and
`pointnet64_xyz` (seeds 1-10, no retraining) are evaluated on these 32 tools with
the frozen path set. The two follow-up claims (`CONFIRMATION_COMPARISONS`:
`memory_pointnet` minus `pointnet64_xyz`, and minus `memory`) are tested on each
set separately with a 95 % bootstrap interval over seeds. A claim is confirmed on
a set if its interval excludes zero in the same direction as before; the sets are
not pooled.

*Diagnostic probes* (`effector_geometry/probes.py`, `DIAGNOSTIC_RUNS`;
`evaluate_path.py --probe`, `PROBE=<name>` in `run.sh`). Each probe changes one
input of an existing checkpoint; the tool, paths and physics are unchanged.

| Probe | What changes | Question |
| --- | --- | --- |
| `cloud_fixed` | every tool is observed as training tool 100's cloud | does the policy use the observed shape? |
| `memory_reset` | the LSTM state is cleared before every step | does it use the history of the interaction? |
| `cloud_noise` | 5 mm noise on every point (training: 2 mm) | how robust is it to a noisy cloud? |
| `cloud_pose` | cloud rotated 5° about a random axis and shifted 5 mm | ... to a mount calibration error? |
| `cloud_partial` | only the side of the surface facing a random horizontal view | ... to one camera's view of the tool? |

`memory_pointnet` is evaluated under all five, `pointnet64_xyz` under the four
cloud probes, and `memory` under `memory_reset`, on the held-out and
unseen-family tools (200-207, 300-307). Each probe is compared with the same
checkpoints' normal evaluation, paired by seed (`summarize_path_evals.py --compare
... --paired`: a 95 % bootstrap interval over the per-seed differences). How the
results are read, fixed now:

- If `cloud_fixed` lowers `memory_pointnet` to about `memory`'s level, its gain
  over `memory` comes from the shape. If `memory_reset` lowers it to about
  `pointnet64_xyz`'s level, its gain over `pointnet64_xyz` comes from the history.
- Under the cloud errors, a policy that can also infer the tool from the
  interaction should lose less than one that relies on the cloud alone; the two
  policies' paired losses are compared descriptively.

**Protocol v5: more training tools, and longer ones** (2 December, fixed before
any v5 run). Every study so far trained on the same 16 tools, while prior work on
unseen tools trains on hundreds to thousands, and every scaling study found
(see `reports/Methods for unseen tool generalization.md`) still improves well
past 16. Two questions follow: does generalization grow with the number of
training tools, and do the failures on tools longer than any training tool come
from missing coverage? `SCALING_ARMS` in `effector_geometry/protocol.py` changes
only the training tools; the policy (`memory_pointnet`), reward, contact-start
share, 16,384 environments, 1,000 iterations and the evaluation are unchanged.

- *Nested banks.* A K-tool arm trains on the first K seeds of `SCALING_BANK`
  (training tools 100-115, then generator seeds 1000-2007), for K = 64, 256 and
  1,024. K = 16 is the existing training set: the existing `memory_pointnet`
  runs (seeds 1-10) are the 16-tool arm.
- *Stretched bank.* 256 tools: the natural 256-tool bank's first 128, plus the
  first 128 generator seeds from 3000 up whose length or lever arm exceeds the
  16 training tools' (25.3 and 11.4 cm; `SCALING_STRETCH_SEEDS`, listed by
  `scripts/tool_bank.py --stretch`). It differs from the natural 256-tool bank
  only in covering longer tools.
- *Ranking check.* `pointnet64_xyz` and `memory` are also trained on the natural
  256-tool bank (seeds 1-3; `SCALING_RANKING_POLICIES`). Each policy's 256-tool
  arm is compared with its existing 16-tool arm, and the three pairwise
  differences at 256 tools with the same differences at 16 tools: does the
  ranking hold with more tools, or does a shape-only policy catch up?
- *Contact starts.* The 16-tool runs drew on 16 × 4,096 recorded starts; every
  bank gets the same total, split evenly (64 tools: 1,024 each, 256: 256, 1,024:
  64). `make_contact_starts.py --tool-seeds` records many tools per simulation,
  at most 1,024 worlds each with blocking CUDA launches, each simulation in its
  own process and retried if it crashes: the pilot's 4,096 worlds per simulation
  crashed with Warp's CUDA error 700, a diagnostic job (2 Dec) ran cleanly at
  1,024 worlds or with `CUDA_LAUNCH_BLOCKING=1`, and the next pilot ran 25
  simulations in one process before the 26th crashed on creation. Rule fixed
  before the runs: a tool whose scripted close-in keeps fewer than 25 % valid
  starts stays in its bank and trains from the fixed arm pose only (an empty
  starts file), as long as that is at most 20 % of the tools recorded together
  (at least one); more stops the recording as a systematic failure. In the pilot,
  17 of the first 400 tools of the 1,024-tool bank fell below 25 %, 5 of them with
  no valid start (among them tool 1008, a short-neck scoop).
- *Seeds and evaluation.* Seeds 1-3 per new arm. Every checkpoint is evaluated
  on all 48 test tools (held-out 200-207, unseen-family 300-307 and the 32
  confirmation tools) and on the 16 original training tools, with the frozen
  path set, and under the probes `cloud_fixed` and `memory_reset` on 200-207 and
  300-307.
- *Planned comparisons* (`SCALING_COMPARISONS`, 95 % bootstrap interval over
  seeds): success on all 48 test tools, and per test set, for 1,024, 256 and 64
  tools against 16; and for the stretched bank against the natural 256-tool bank,
  on the test tools beyond the 16 training tools' range
  (`SCALING_OUT_OF_RANGE_TOOLS`: 202, 204, 206, 301, 303, 304, 306, 402, 405, 411,
  500, 501, 603 and 607). In the natural banks about a fifth of the tools already
  lie beyond that range (21 % of the 1,008 new bank seeds); in the stretched
  bank, half.
- *Read-outs fixed now.* If success keeps rising from 256 to 1,024 tools,
  the 16-tool results understate what this policy can do, and later method
  comparisons should use the larger bank. If the stretched bank helps on the
  out-of-range tools but not elsewhere, the long-tool failures were missing
  coverage. If it does not help, they are a limit of the controller or the
  physics, which no representation change will fix. The probes show whether the
  policy leans more on the shape or on the history as the bank grows.

**Protocol v6: what the policies use** (3 December, fixed before any v6 run).
No training: the three 256-tool arms of v5 (`memory_pointnet`, `pointnet64_xyz`,
`memory`; seeds 1-3; `ANALYSIS_*` in `effector_geometry/protocol.py`) are
evaluated to ask three questions.

- *How much history does the memory use?* Memory-window probes
  (`memory_window5`, `10`, `25`, `50`, `100`) clear the recurrent state every k
  steps (0.1-2 s), so the policy remembers at most its last k steps;
  `memory_reset` is k = 1 and the unprobed evaluation k = ∞. Run for `memory` and
  `memory_pointnet` on 200-207 and 300-307 (128 paths per type), each paired by
  seed with the same checkpoints' unprobed evaluation. Where success levels off
  is the history the policy needs. Clearing the state mid-episode is new to the
  policy, so short windows may understate what a policy trained with them could do.
- *When does the memory hold the tool?* On the analysis tools (below), the
  recurrent arms save their LSTM hidden state every 0.2 s for 16 episodes per
  path type (`evaluate_path.py --save-hidden`). `scripts/analyze_hidden_state.py`
  fits a ridge regression from the hidden state to each shape descriptor,
  cross-validated across tools, and compares it with the same regression from
  the observed state alone: the rise of R² over the episode shows when the
  memory has inferred the tool beyond what the current observation shows.
- *Which part of the tool does the shape encoder use?* Region probes show the
  PointNet arms a cloud drawn only from the head, only the support (neck and
  segments), only the tip (within 2 cm of it), or all but the tip, against
  `cloud_resample` (a draw from the whole surface, the control); on 200-207 and
  300-307, paired by seed. `scripts/point_importance.py` adds PointNet's critical
  points (Qi et al., 2017): the share of the max-pooled channels each region wins,
  against its share of the points. Max-pooling favours extreme points even
  untrained (the tip lies at the largest z: an untrained encoder already gives
  the tip about twice its share), so randomly initialized encoders are the
  reference; what training changed is the difference.
- *Which tool properties favour memory or the shape?* All three arms are
  evaluated on 200 new tools from the default generator (`ANALYSIS_TOOLS`,
  6000-6199, never trained on; 32 paths per type).
  `scripts/analyze_tool_features.py` sets per-tool success, and each pairwise
  difference, against the shape descriptors: rank correlations, a multiple
  regression on standardized descriptors with bootstrap intervals over tools, a
  depth-2 regression tree (leaves of at least 20 tools) as readable rules,
  k-means clusters of similar tools, and success per head type. The v2 analysis
  found memory ahead on tools whose tip sits on the mount axis and geometry ahead
  on tools whose tip sits far to the side (24 tools); 200 tools test that with
  far more power.
- *Read-outs fixed now.* All v6 results are descriptive: no planned confirmatory
  comparison. A memory window that already matches the unprobed policy means the
  memory needs only that much history. A region whose removal costs most is the
  part of the tool the shape input is read from. A tree split or cluster where
  `pointnet64_xyz - memory` changes sign names the tools for which each kind of
  information matters.

**Protocol v7: the start posture** (4 December, fixed before any v7 run). No
training. A tool too long for the standard start posture starts with the mount
raised just enough to clear the disk (`mjlab_scene.start_posture`), and the
observed mount height then shows its length: in v6 the observation alone gave the
tool length with R² 0.66 at the first step. The `start_shared` probe starts every
tool from one posture instead, raised by the largest lift any test or analysis
tool needs (`scripts/shared_start_posture.py`; `POSTURE_*` in
`effector_geometry/protocol.py`). Actions are differential-IK steps, so only the
start changes, not what an action does.

- *Does a policy read the tool from its start?* The three 256-tool arms (seeds
  1-3) are evaluated under the probe on the 48 test tools (128 paths per type),
  each paired by seed with v5's normal evaluation of the same checkpoints
  (`scripts/analyze_posture_probe.py`). A short tool now starts where only the
  longest tool normally does, so a policy reading the length from its start is
  misled most on the tools whose own start is the standard one, and on the other
  tools the more, the higher the shared start sits above their own. The start is
  also unfamiliar to those tools. `pointnet64_xyz` is the control: told the
  length by its point cloud, and without memory to carry the start along.
- *When does the memory hold the tool, with every start alike?* `memory` saves its
  hidden state under the probe on the 200 analysis tools, as in v6; with every
  start alike, the observation no longer shows the tool at the first step, and
  `analyze_hidden_state.py` shows whether the hidden state still gets the tool
  from the interaction.
- *Read-outs fixed now.* A recurrent arm whose change under the probe falls
  below the control's on the standard-start tools (95 % bootstrap interval over
  seeds excluding zero), with a negative rank correlation between a tool's extra
  lift and its loss beyond the control, reads the tool from its start. A change
  no larger than the control's means the start was not what told it the tool.
  Once the tool touches the disk, the contact posture still shows the length
  physically, so the probe removes only the start cue.

**Protocol v8: the start posture within the training range** (4 December, after
v7's results). v7's shared start sat 15.9 cm above the standard posture, beyond
every training start (at most 13.1 cm). All three arms lost 30-49 points, the
control as much as `memory` (−47.6 against −49.2), so the losses came from the
unfamiliar start, and the v7 read-out could not separate a misread length from
it. The `start_shared_in_range` probe (`scripts/shared_start_posture.py
--within-training`) raises the shared start only as far as the tallest probe
tool whose own lift is within the training range needs; tools that need more are
listed as `excluded` and not evaluated. Arms, tools, paths, the hidden-state run
and the read-outs are those of v7.

**Protocol v9: start offsets, and where the best policies still fail** (5
December, after v8's results, fixed before any v9 run). No training.

- *Height or any unfamiliar start?* Under v8's in-range shared start, `memory`
  lost 16.6 points beyond the control, but about as much on tools whose own start
  is raised as on the others. Each of the 30 test tools whose own start is the
  standard posture (`OFFSET_EVAL_TOOLS`) now starts with the mount raised by 3, 6
  or 9 cm (`start_raise<k>`), or moved back towards the robot base by as much at
  the same height (`start_back<k>`; `mjlab_scene.offset_posture`, orientation
  kept). Both moves are equally far from the usual start, but only the height went
  with the tool in training. Every raised start stays below the highest training
  start (13.1 cm). Same three 256-tool arms and seeds and protocol paths, paired
  by seed with v5's normal evaluation (`scripts/analyze_offset_probe.py`).
- *Read-outs fixed now.* The height-specific change is the raise's change minus
  the move back's of the same length. A recurrent arm reads the tool from its
  start height if its height-specific change beyond the control's
  (`pointnet64_xyz`), averaged over the offsets, is negative with a 95 %
  bootstrap interval over seeds excluding zero, and larger at 9 cm than at 3 cm.
  If the raise costs no more than the move back, v8's loss was a general
  sensitivity to an unfamiliar start.
- *Descriptive, from existing runs.* Whether the v5 runs were still improving at
  1,000 iterations (`plot_training_curves.py --by-bank`), and why the best
  policies' episodes fail, per arm and tool set (`scripts/failure_breakdown.py`,
  the v4 categories). Failures dominated by near-misses point to tracking
  precision, which a better-informed critic and a path curriculum target; failures
  far off the path or short of a checkpoint point to the tool.

**Protocol v10: a better-informed critic and a tolerance curriculum** (5
December, after v9's results, fixed before any v10 run). v9 found that the best
policy (`memory_pointnet`, stretched 256) fails mostly by small margins: 61 % of
its failures stay within 3.5 cm of the path. Two training changes aim at that;
neither changes the actor's observations, the reward weights, the success rule or
the evaluation.

- *Privileged critic* (`--privileged-critic`, run names `pc_`). Besides the actor's
  observations, the critic sees what the success rule is decided on (signed and
  worst cross-track error, progress, checkpoints passed, stable-finish time, the
  success latch, the termination limit), the share of the episode left, the path
  2-16 cm ahead, the tool's descriptors (length, lever arm, tip offset, tip
  width, mass) and the offset from the tool to the disk (asymmetric actor-critic,
  Pinto et al., RSS 2018). Evaluation loads only the actor.
- *Tolerance curriculum* (`--tolerance-curriculum`, run names `tc_`). The limit
  reward ends an episode beyond 3.5 cm. Now each world has its own limit, from
  3.5 cm down to the 2.5 cm rule in five steps: one step tighter after a success,
  one looser after a failure (per world, after Rudin et al., CoRL 2021). Unlike
  `limit3`'s fixed 5 mm margin, which did not reduce cross-track failures, hard
  tools stay at the loose limit while tools the policy masters train at the rule.
  Training logs `Metrics/goal/tolerance_level`.
- *Arms.* `memory_pointnet` on the stretched 256-tool bank, seeds 1-3, the v5
  settings otherwise (limit reward, contact starts 0.5, entropy 0.002, 16,384
  worlds, 1,000 iterations): critic, curriculum, and both. v5's stretched runs
  are the baseline. Each final checkpoint is evaluated on all 48 test tools and
  the 16 training tools (scenario seed 2002, 128 paths per type).
- *Read-outs fixed now.* Primary: success on all 48 test tools, each arm minus
  the baseline, 95 % bootstrap over seeds (`summarize_path_evals.py --compare`).
  An arm helps if that interval excludes zero. Mechanism: the near-miss share of
  all episodes (`scripts/failure_breakdown.py`) should fall; if success rises
  without fewer near-misses, the gain came from elsewhere. Three seeds detect only
  large differences (v5's seed spread was 2-4 points); a difference inside the
  interval is not a result.

**Protocol v11: pushing other objects** (6 December, after v10's results, fixed
before any v11 run). Every policy was trained on one disk (3 cm radius, 3 cm tall,
100 g) and observes only its centre: the distance from the mount and to the goal,
and its velocity. It never sees the object's shape, size or mass, so a different
object can be noticed only through how it moves. v11 trains nothing new: existing
checkpoints push other objects (`evaluate_path.py --probe object_<name>`,
`PROTOCOL_VERSION = 11`).

- *Objects* (`probes.OBJECTS`; one property changed each, all 3 cm tall and resting
  flat, so the success rule's height and upright checks mean the same):
  - size: disks of 2 and 4 cm radius;
  - physics: 50 g and 300 g; friction 0.4 and 1.5, applied to the object's
    contacts with the floor and the tool. Training's contacts take the larger of
    the two surfaces' values: 1.0 with the floor, 0.7 with the tool;
  - shape: a square box, a 2:1 rectangular box and a hexagonal prism, each with
    the disk's footprint area (28.3 cm²). Unlike a disk, they turn when pushed
    off-centre.
- *Arms.* The three 256-tool policies of v5 (`memory_pointnet`, `pointnet64_xyz`,
  `memory`) and v10's best (critic + curriculum, stretched bank), seeds 1-3, final
  checkpoints, on all 48 test tools with the protocol paths. The normal
  evaluations are the existing ones. A tool whose start would touch a larger object
  (the start check grows with the object's footprint) is not evaluated under that
  probe: 304, 306, 404 and 600 for the 4 cm disk, 304 and 600 for the rectangle,
  600 for the hexagon.
- *Read-outs fixed now* (`scripts/analyze_object_probe.py`). Per arm and object, the
  change in success from the same checkpoints' normal evaluation on the tools
  evaluated under it, paired by seed, with a 95 % bootstrap interval. An object
  change hurts an arm if the interval lies below zero. Memory question:
  `memory_pointnet`'s change minus `pointnet64_xyz`'s (same bank, no memory),
  resampling each policy's seeds. The memory helps with an unannounced object if
  that difference is positive with the interval excluding zero. The shape group is
  the primary test; size and physics are reported alongside. v10's arm against v5's
  `memory_pointnet` is descriptive only (another bank and training).

**Protocol v12: tools unlike the training ones** (6 December, after v11's results,
fixed before any v12 run). Every training and test tool so far is one support with
one head; the hammers, hooks and forks changed only the head. v12 trains nothing new:
existing checkpoints push with 48 new tools (`NOVEL_*`, `PROTOCOL_VERSION = 12`),
which `check_training_tools` refuses for training.

![The 48 new tools of protocol v12](docs/figures/story/0_new_tools_gallery.png)

- *Tools*, in four groups:
  - control (7000-7007): the training generator, new seeds;
  - new heads (4 each): ring, rake, notch and star, on the generator's supports;
  - new structure (4 each): two arms with a head each, a side arm beside the main
    support, and a closed loop (`novel_tools.generate_structure`);
  - everyday tools (12): simplified spatula, wrench, cane, brush, ladle, squeegee,
    paint roller, hoe, racket, key, tongs and mug (`novel_tools.EVERYDAY`).
- *Choice without a policy* (`scripts/novel_tool_bank.py`). The first seeds of each
  family that have a start posture and move the disk at least 8 cm in at least one
  direction of a scripted push (native MuJoCo). All 48 first candidates passed, so
  none was left out.
- *Arms.* v10's best (critic + curriculum), the stretched-bank policy it improved on,
  and v5's `pointnet64_xyz` and `memory` (256 tools): seeds 1-3, final checkpoints,
  the protocol paths.
- *Read-outs fixed now* (`scripts/analyze_novel_tools.py`). A group is harder than the
  control for an arm if the 95 % bootstrap interval of group minus control, resampling
  the training seeds and the tools of each group, lies below zero. v10's gain holds on
  unlike tools if v10's best minus the stretched-bank policy, on the 40 tools without
  the control, has an interval over seeds above zero; it is called robust only if the
  interval over seeds and tools is above zero too. Everything else is descriptive,
  including the success per family (4 tools each).
- *How different they are* (`scripts/tool_novelty.py`, descriptive). The first idea was
  to count only tools further from the training tools than nearly all earlier test
  tools. It was dropped before any run: the distance between surfaces in the mount
  frame mostly measures where a bent support ends, not the shape. The distance used
  instead compares the distances between pairs of surface points, so it does not depend
  on how the shape is held. It is coarse (it hardly sees a star's spikes), so no tool is
  chosen or left out by it. Median distance to the nearest of the 384 tools in the
  two 256-tool training banks: 0.15 cm for the earlier 48 test tools, 0.13 control, 0.17
  new heads, 0.31 new structure, 0.18 everyday tools. 15 of the 40 new tools are further
  away than 90 % of the earlier test tools.

**Protocol v13: training on varied disks** (8 December, after v12's results, fixed
before any v13 run). The object is the largest known weakness of the best policy: with
a 2 cm disk it loses 26 points and with a slippery one 11 (v11). Every policy was
trained on one disk, and in v11 memory did not help with an unannounced object. v13
trains on disks that differ, and asks whether that helps and whether memory is then
worth more (`--vary-objects`, run names `vo_`, `PROTOCOL_VERSION = 13`).

- *Disks* (`object_variation.ObjectRanges`). Each of the 16,384 worlds keeps one disk
  for the whole run, as it keeps one tool: radius 2-4 cm (uniform), mass 50-300 g,
  friction 0.4-1.5 with the floor and, drawn separately, 0.4-1.5 with the tool (all
  log-uniform). The ends are v11's size and physics probes, and the standard disk (3 cm,
  100 g, 1.0 and 0.7) lies inside. Height and shape never change, so v11's square,
  rectangle and hexagon stay unseen. One of the 256 tools (1085) starts too close to the
  disk for a 4 cm radius and gets disks of up to 3.25 cm.
- *Who knows the disk.* The actor's observations are unchanged: it can notice a disk only
  through how it moves. The privileged critic is told radius, mass and both frictions.
- *Contact starts* were recorded with the 3 cm disk. The disk and its path are moved
  along the first 2 cm of the path by the difference in radius, so the tool starts as
  close to the rim as it was recorded (`contact_starts.shift_for_radius`).
- *Arms.* v10's best recipe (stretched 256-tool bank, critic, curriculum, the v5 settings
  otherwise) with varied disks, seeds 1-3: `memory_pointnet` ("varied, memory") and
  `pointnet64_xyz` ("varied, no memory"). v10's best policy is the baseline ("one disk").
  Final checkpoints, all 48 test tools, the protocol paths, normally and under v11's
  nine object probes; the baseline's evaluations exist (v10, v11).
- *Read-outs fixed now* (`scripts/analyze_varied_objects.py`; 95 % bootstrap over each
  arm's seeds). Varied training helps if "varied, memory" minus "one disk" is above zero
  on the six size and physics probes. These lie at the ends of the training ranges, so a
  gain there is expected; it carries over to new objects only if the difference on the
  three new shapes is above zero too. It has a cost if the difference on the standard disk
  is below zero. Memory helps with an unannounced object if the change from the standard
  disk to the six probes is better with memory than without (v11's measure).
- *Limits known now.* There is no one-disk policy without memory trained with the critic
  and the curriculum, so v13 shows whether memory helps under varied training, not how
  much the variation itself changed that. Three seeds detect only large differences.
- *Training length.* 1,000 iterations, as before. Varied disks may take longer to learn;
  `plot_training_curves.py` shows whether the seeds still rise over the last 200
  iterations. More iterations would be a new protocol version, not an extension of v13.
- *Physics check before any run* (native MuJoCo, a flat pusher whose lowest point is
  2 or 2.5 cm above the floor, 72 combinations of the ranges' ends and the standard
  friction). One disk tipped beyond the success rule's limit (2 cm, 50 g, floor 1.5, tool
  0.4, touched at 2.5 cm); the others stayed upright. The seven slowest pushes were all
  300 g disks at floor friction 1.5. These corners are rare in the sampled disks, so the
  ranges were kept.

**Protocol v14: other kinds of path** (8 December, fixed before any v14 run). Every policy
was trained and evaluated on one family of paths: ahead of the robot, 12-16 cm long,
straight or with one bend of 3.5-4.5 cm. v14 trains nothing new. It asks whether the best
policy follows other paths, and so whether training on varied paths is worth a version of
its own (`paths.NEW_PATHS`, `PROTOCOL_VERSION = 14`). It does not depend on v13, so the
effects of varied objects and of varied paths stay apart.

- *Paths.* Each of the 128 evaluation paths is changed in one thing, so path i of every
  kind starts where the protocol's path i starts. Turned paths go left and right, to the
  side the original curve bends to.

  | Kind | What changes | Compared with |
  |---|---|---|
  | `turned_45` | straight, 45 degrees to the side | protocol straight |
  | `turned_90` | straight, 90 degrees to the side | protocol straight |
  | `long_straight` | 18-22 cm instead of 12-16 cm | protocol straight |
  | `long_curve` | 18-22 cm instead of 12-16 cm | protocol curve |
  | `sharp_curve` | a bend of 5.5-6.5 cm instead of 3.5-4.5 cm | protocol curve |
  | `s_curve` | 18-22 cm with two opposite bends of 3-3.5 cm | `long_curve` |

- *What the policy sees* is unchanged: the goal and the path 2, 4, 6 and 8 cm ahead of the
  disk. Nothing tells it the kind of path.
- *Arm.* v10's best policy (critic + curriculum), seeds 1-3, final checkpoints, all 48 test
  tools, the unchanged success rule and 10 s per episode. Its evaluations on the protocol
  paths exist (v10).
- *Read-outs fixed now* (`scripts/analyze_new_paths.py`). A kind of path is a weakness if the
  policy loses at least 10 points against the kind it is compared with, and the 95 %
  bootstrap interval of the difference, resampling the training seeds and the tools, lies
  below zero. Training on varied paths is proposed as a new version if there is at least one
  weakness. Everything else is descriptive, including why episodes failed.
- *Checks before any run, without a policy.* For each of the 48 tools, inverse kinematics
  looked for arm postures that put the tool behind the disk along the path, within the
  task's limit on the mount's tilt, from the farthest start. All tools reach all six kinds.
  At 24 cm, one or two tools no longer do, so the long paths stop at 22 cm. This shows that
  the arm can get there, not that a push succeeds. A disk that follows its path exactly
  passes the success rule for every kind, and one pushed straight to the end of a curve or
  S-curve fails it (`tests/test_new_paths.py`). On the protocol paths, the best policy's
  successful pushes on the held-out tools take 1.7-1.8 s (median; seed 1) and 99 % take at
  most about 5 s, so 10 s leaves room for longer paths.
- *Limits known now.* Paths towards the robot are not tested. A turned path also needs the
  tool at the side of the disk, so a loss there can come from the approach as well as from
  the push.

**Protocol v15: the missing policy and more seeds for v13** (8 December, fixed before any
v13 result). v13 cannot say how much the varied disks themselves changed the value of
memory, because no policy without memory was trained on one disk with the critic and the
curriculum, and its main comparison rests on three seeds. v15 adds both
(`MORE_SEEDS_*`, `PROTOCOL_VERSION = 15`). It changes no training recipe.

- *Runs.* "one disk, no memory": v13's policy without memory, trained on the standard disk
  (seeds 1-3). Seeds 4 and 5 of "varied, memory" and of "one disk" (v10's best policy).
  Together 7 runs. Evaluated like v13: final checkpoints, all 48 test tools, the protocol
  paths, normally and under v11's nine object probes.
- *Read-outs fixed now* (`scripts/analyze_varied_objects.py --study v15`; 95 % bootstrap over
  each arm's seeds). v13's four questions again, the main comparison with five seeds per
  arm. Varied training also helps without memory if "varied, no memory" minus "one disk, no
  memory" is above zero on the six size and physics probes. Varied training makes memory
  worth more if memory's advantage in the change from the standard disk to these probes is
  larger after varied training than after training on one disk (the difference of the two
  differences is above zero).
- *Which answer counts.* v13 is analysed as planned with seeds 1-3. Where v15 asks the same
  question with five seeds, its answer is the final one, whichever way it goes. No further
  seeds follow from the result.

**Protocol v16: training on varied paths** (8 December, after v14's results, fixed before any
v16 run). v14 found that the best policy almost never follows a path turned by 90 degrees,
loses 34 points at 45 degrees and 11 on long curves. v16 trains on such paths, alone and
together with v13's varied disks (`--vary-paths`, run names `vp_`, `PROTOCOL_VERSION = 16`).

- *Training paths* (`paths.VARIED_PATHS`), drawn anew every episode, half straight and half
  curved, with the disk's start region unchanged:

  | | Protocol paths | Varied, straight | Varied, curved |
  |---|---|---|---|
  | Direction | ahead | up to 90 degrees to either side | up to 45 degrees to either side |
  | Length | 12-16 cm | 12-22 cm | 12-22 cm |
  | Bend | 0 or 3.5-4.5 cm | 0 | 3.5-6.5 cm |

  Curves turn less because a sharp bend already starts and ends up to 60 degrees off its
  direction. Five of v14's six kinds lie inside these ranges. S-curves have two bends and
  stay unseen.
- *Contact starts* bring the path they were recorded for, so they are recorded again for
  the varied paths, with the same controller, number and rules (`make_contact_starts.py
  --vary-paths`, a folder of their own). Training refuses starts recorded for other paths.
- *Arms.* v10's best recipe with memory, seeds 1-3: "varied paths" (standard disk) and
  "varied disks and paths" (v13's disks too). "one path family" is v10's best policy, seeds
  1-3. Final checkpoints, all 48 test tools, on the protocol paths and v14's six kinds; "varied
  disks and paths" also under v11's object probes.
- *Read-outs fixed now* (`scripts/analyze_varied_paths.py`; 95 % bootstrap over seeds and
  tools, as in v14). Varied paths help if "varied paths" minus "one path family" is above
  zero on the mean of the five trained kinds, carry over if it is above zero on the
  S-curves, and have a cost if it is below zero on the protocol paths. v14's rule then says
  which kinds are still weaknesses. Adding varied disks has a cost if "varied disks and
  paths" minus "varied paths" is below zero on the trained kinds.
- *Both together on other objects* (`scripts/analyze_varied_objects.py --study v16`; over
  seeds, as in v13). The policy trained on both helps if it is above "one disk" on the six
  size and physics probes. Adding varied paths has a cost if it is below "varied, memory".
- *Check before any run, without a policy.* For 32 of the 256 training tools, inverse
  kinematics looked for arm postures along the longest and sharpest training paths at 0, 45
  and 90 degrees, from the outermost starts and within the limit on the mount's tilt. All of
  them reach all paths. This shows that the arm can get there, not that a push succeeds.
- *Limits known now.* A gain on the trained kinds is expected; the S-curves are the only
  new kind, and the baseline is already good on them (85 %). The evaluation paths are fixed
  directions inside the training range, not its full width. Training stays at 1,000
  iterations, although varied paths may take longer to learn; `plot_training_curves.py`
  shows whether the seeds still rise. Three seeds detect only large differences.

**Evaluation.** The final checkpoint of every run; no checkpoint is selected by
held-out performance. Each checkpoint is evaluated on every held-out tool with
the frozen path set (scenario seed 2002, 128 straight and 128 curved paths) and
the unchanged success rule (checkpoints within 2.5 cm, maximum cross-track 2.5 cm,
stable finish for 0.3 s).

**Primary metric.** Success on the held-out tools: per training seed, the mean
over the 8 tools and both path types; reported as mean ± sd over the 10 seeds
(`summarize_path_evals.py` prints it as "on held-out tools").

**Comparisons.** Three planned differences in the primary metric, each with a 95 %
bootstrap interval over seeds (resampling each policy's 10 seeds;
`summarize_path_evals.py --compare`): geometry minus blind (the value of being
told the shape), memory minus blind (the value of inferring it from
interaction), and geometry minus memory (what interaction leaves to explicit
knowledge). A difference counts only if its interval excludes zero; smaller ones
are reported as no detectable difference, not as a trend. These three are the
only confirmatory comparisons; everything else below is descriptive.

**When, how and why** (descriptive analysis, planned now):

- *When:* per-tool success of each policy against the shape descriptors (length,
  lever arm, tip offset, tip width, mass, bends, head) over all 24 tools, as rank
  correlations and plots; separately for the three extrapolation tools.
- *How:* whether the memory policy adapts within an episode: from the saved
  evaluation traces, where along the path each policy's worst cross-track error
  occurs (first quarter, before the first checkpoint, against the rest). A policy
  that infers the tool from contact should err early and recover; one that cannot
  should err throughout.
- *Why:* failure reasons per policy and tool (cross-track, missed checkpoint, no
  stable finish), and whether tools whose simulation is less accurate (below)
  stand out.

**Also reported.** Success per held-out tool and per path type; success on the
training tools (same procedure) and the gap to held-out tools; stalled seeds
(completion below 20 %), counted, not dropped. The single-tool baseline (tool 15:
96.5 % straight, 95.7 % curve) is the reference for what one tool can reach.

**Go/no-go before the full study.** First, blind and geometry are trained with
seeds 1-3 only and evaluated on the training tools. Go (the full study above) if
either reaches a mean success of at least 50 % (both path types) with at most one
stalled seed. Otherwise one retry with twice the iterations; if that also fails,
the study switches to the fallback: one fixed tool and varying pushed objects,
with the same question, policies and metric. The go/no-go runs are not part of the
study's results, and held-out tools are not evaluated for them.

*Result (job 20, 24 November): go.* Mean success on the 16 training tools
(per seed: mean over tools and both path types):

| Policy | Straight | Curve | Per seed | Mean | Tools at 0 % per seed |
| --- | --- | --- | --- | --- | --- |
| blind | 54.0 ± 7.9 % | 48.9 ± 9.4 % | 41.5, 57.7, 55.1 | 51.4 % | 6, 3, 5 |
| geometry | 85.9 ± 3.9 % | 82.5 ± 5.0 % | 85.4, 87.9, 79.3 | 84.2 % | 0, 0, 1 |

No seed stalled. The blind policy failed on three of the four shortest tools
(109, 113, 111: 4.8-7.8 cm long; success 0-8 %, completion 6-25 %), which
the geometry policy pushed at 88-94 %, and on tool 100. Both did poorly on the
shortest tool, 105 (3.5 cm; geometry 24 % straight, 15 % curve). These runs were
moved out of `outputs/` before the study, so they are not mixed into its
summaries; the study retrains seeds 1-3.

**Simulation accuracy.** No tool is excluded. Before any training, the contact
check (`run.sh contacts`, mesh-converted tools, native MuJoCo against MuJoCo
Warp on the CPU) gave a median final disk-position difference of 0.14 cm over
the 72 pushes of the 24 tools; 64 were within 1 cm. Training tools 102, 103, 106,
108, 112 and 114 and held-out tool 204 had at least one push differing by more
than 1 cm (tool 204: 3.2 cm); per-tool results for these tools are read with
that in mind. Converting parts to meshes changed this only for sphere heads
(tool 114: 0.2 to 3.4 cm; the faceted sphere touches the disk at five points,
of which Warp keeps one) and slightly for cross heads.

### Study results (protocol v2)

Three parallel batch jobs (24-25 November): blind, memory and geometry, seeds
1-10 each, 16384 environments and 1000 iterations, every final checkpoint
evaluated on the 8 held-out and the 16 training tools (720 evaluations, 256 paths
each). No run crashed; the NaN guard reset a few diverging worlds per run.

**Primary metric** (success on the held-out tools, mean ± sd over 10 seeds, both
path types; training tools for comparison):

| Policy | Held-out tools | Training tools | Gap |
| --- | --- | --- | --- |
| blind | 18.1 ± 14.3 % | 51.1 ± 15.6 % | 33 points |
| memory | **54.3 ± 9.6 %** | 71.7 ± 11.4 % | 17 points |
| geometry | 44.4 ± 13.9 % | **81.5 ± 5.3 %** | 37 points |

**Planned comparisons** (held-out tools, 95 % bootstrap interval over seeds; all
three exclude zero):

- geometry minus blind: +26.3 points [+14.0, +37.4]: being told the shape helps;
- memory minus blind: +36.2 points [+25.5, +45.9]: inferring the tool from
  interaction helps more;
- geometry minus memory: −9.8 points [−20.3, −0.1]: on unseen tools the memory
  policy is better, though the interval only just excludes zero.

On the training tools the order of the two reverses (geometry minus memory +9.9
points [+2.6, +17.5]): told the shape, the policy fits the 16 tools it saw best,
but this advantage carries over less to new shapes (a 37-point drop against 17).

**How robust these are** (sensitivity checks added after the study; the planned
comparisons above stay as specified). The planned interval resamples training
seeds only, so it treats the 8 held-out tools as fixed. Resampling the tools as
well (`summarize_path_evals.py --compare` prints both; the same tools for both
policies):

| Comparison | Difference | Seeds only (planned) | Seeds and tools |
| --- | --- | --- | --- |
| geometry − blind, held-out | +26.3 | [+14.0, +37.4] | [+6.9, +45.9] |
| memory − blind, held-out | +36.2 | [+25.5, +45.9] | [+19.3, +56.4] |
| geometry − memory, held-out | −9.8 | [−20.3, −0.1] | [−29.3, +8.1] |
| geometry − memory, training | +9.9 | [+2.6, +17.5] | [−3.0, +22.5] |

Both learning policies beating the blind one holds either way. Which of memory
and geometry is better does not: with other tools held out, the order could
differ, on unseen and on training tools alike. Read it as: memory is at least as
good as geometry on unseen tools, and the per-tool pattern below (when) says on
which kinds of tools each one leads.

The training budget also favours one side. Training success (contact-start
episodes included; `scripts/plot_training_curves.py`) had levelled off for the
geometry policy but not for the memory policy:

| Policy | Iterations 400-499 | 700-799 | 900-999 | Seeds still rising (> 3 points over the last 200) |
| --- | --- | --- | --- | --- |
| blind | 38.9 % | 60.3 % | 63.2 % | 3 of 10 |
| memory | 46.3 % | 78.2 % | 84.1 % | 6 of 10 |
| geometry | 53.0 % | 91.4 % | 92.8 % | 1 of 10 |

![Training curves](docs/figures/training_curves.png)

With more iterations the memory policy would probably improve further, so its
deficit on the training tools may partly reflect the fixed budget of 1000
iterations rather than a limit of the approach.

**When** (descriptive; success per held-out tool, mean over seeds, both path
types, blind / memory / geometry): sphere 200 (7.1 cm) 19 / **91** / 80; frustum
203 (6.6 cm) 20 / **87** / 28; cross 205 72 for memory against 53-57; sphere 207
and cylinder 201 about equal for memory and geometry (49-62); the extrapolation
tools: 206 (largest lever arm, 13 cm) 0 / 26 / **45**, and the two longest, 202
(30 cm) 4 / 26 / 11 and 204 (25.7 cm) 10 / 20 / 18; the shortest training tool,
105 (3.5 cm), 9 / 73 / 22. Over all 24 tools (`scripts/analyze_tools.py`,
Spearman rank correlation with a permutation p-value; 28 correlations, so
descriptive), no descriptor explains a single policy's success well (all |rho| ≤
0.41), but which of memory and geometry does better follows how far the tool
reaches sideways: the per-tool difference memory minus geometry falls with lever
arm (rho −0.61, p = 0.002), tip offset (−0.59, p = 0.004) and tip width (−0.49,
p = 0.02), and not with length (−0.01). Memory leads on tools whose tip sits on
the mount axis (105, 200, 203: tip offset at most 0.7 cm), geometry on tools
whose tip sits far to the side (103, 111, 206: 6.6-10.9 cm). No policy handles
tools longer than any in training.

![Success against tool shape](docs/figures/success_vs_shape.png)

*Success per tool (mean over 10 seeds, both path types) against length, tip
offset, lever arm and mass; circles training tools, triangles held-out tools.*

**How** (`scripts/analyze_traces.py`, from the saved disk traces): the
differences come mostly from whether the policy makes contact at all, not from
how well it tracks the path afterwards. Share of episodes in which the disk moved
at least 5 mm, and the time until it did, on the held-out tools:

| Policy | Disk moved | Time to move it | Worst error before the first checkpoint | Largest error before / after it |
| --- | --- | --- | --- | --- |
| blind | 64 % | 1.68 s | 58 % | 1.33 / 1.51 cm |
| memory | 88 % | 1.44 s | 28 % | 1.70 / 2.24 cm |
| geometry | 95 % | 0.94 s | 21 % | 1.64 / 2.87 cm |

The blind policy fails mostly by never moving the disk (on the short tools 200
and 203 in 55-58 % of episodes). The memory policy reaches the disk on short
tools almost always (99-100 % on 105, 109, 113, 200 and 203), later than the
geometry policy on tools it fits well but far more reliably on 105 and 203
(geometry 63 % and 76 %). On tool 206, whose tip is 11 cm off the axis, it is the
other way round: memory moves the disk in only 49 % of episodes, after 4.2 s,
geometry in 97 % after 1.1 s. The protocol's hypothesis that a policy inferring
the tool from contact errs early and then recovers is not supported: the memory
policy's worst error falls before the first checkpoint in 28 % of episodes,
about as often as the geometry policy's (21 %). A reading consistent with these
numbers, not tested further: the memory policy finds the disk by searching until
it touches it, which works when the unknown is how far down the tool reaches and
fails when the tip is far to the side; once in contact, all policies track
similarly. On the long tools 202 and 204 the memory and geometry policies reach
the disk (92-99 % of episodes) but lose it (largest error after the first
checkpoint 3.3-6.8 cm).

**Why** (how episodes end, by the success rule's first unmet condition and the
trace; `analyze_traces.py --out`, `analyze_tools.py`; % of episodes, mean over
the set's tools and seeds):

| Policy, tool set | Success | Never moved the disk | Stopped short | Left the path | No stable finish |
| --- | --- | --- | --- | --- | --- |
| blind, held-out | 18.1 | 36.3 | 29.1 | 15.4 | 1.1 |
| memory, held-out | 54.3 | 11.7 | 10.7 | 22.1 | 1.3 |
| geometry, held-out | 44.4 | 5.4 | 14.3 | 29.7 | 6.2 |
| blind, training | 51.1 | 23.4 | 17.3 | 7.3 | 0.9 |
| memory, training | 71.7 | 4.8 | 5.7 | 17.0 | 0.8 |
| geometry, training | 81.5 | 3.4 | 5.0 | 8.2 | 1.8 |

The blind policy mostly fails before pushing (never moves the disk, or moves it
a little and stops). The geometry policy almost always pushes but on unseen
tools leaves the path most often (29.7 %, against 8.2 % on training tools): told
a new shape, it acts on it confidently and wrongly. The memory policy's failures
are spread out, with leaving the path the largest. On the long tools 202 and 204
every policy fails mainly by leaving the path (memory 52-62 %, geometry 76-81 %);
on tool 206 the memory policy mainly never moves the disk (51 %). The per-tool
table is printed by `analyze_tools.py`.

**Simulation accuracy.** The tools the contact check flagged do not fare worse:
on the training tools all three policies succeed more often on the six flagged
tools than on the other ten (blind 62 against 44 %, memory 76 against 69 %,
geometry 93 against 75 %). The flagged held-out tool, 204, is among the worst,
but it is also an extrapolation tool, so this cannot be told apart from its
length. There is no sign that the less accurate contact simulation drives the
results.

**Visualizations.** `scripts/plot_results.py` draws these from the saved
evaluations (only measured traces; per policy and tool, the training seed whose
success there is closest to the policy's mean, so the pictures are typical):

![Held-out tools](docs/figures/heldout_per_tool.png)

*Success per held-out tool, mean ± sd over 10 seeds, both path types, with each
tool rendered above its bars.*

![Disk paths](docs/figures/trajectories.png)

*The disk's path in the first 24 curved evaluation paths on tool 203 (tip on the
mount axis) and tool 206 (tip 11 cm to the side), each drawn in its path's frame;
green episodes succeed, red fail. On 203 the blind policy stalls early, the
geometry policy loops around the start, the memory policy follows the path; on
206 the blind policy never moves the disk and the memory policy often fails to
start, the geometry policy pushes in most episodes.*

![Disk motion](docs/figures/disk_motion.gif)

*The same episodes over the 10 s horizon.*

Rollout videos of the robot need the trained checkpoints, which stay on UCloud:
`run.sh render` (`scripts/render_rollouts.py`) runs one frozen path per policy
with the same tool and renders the runs side by side, with the reference path,
its checkpoints and the disk's trail drawn into the scene, as MP4 and GIF. A
single rollout shows behaviour, not a success rate: it is a new episode, not a
replay of the evaluation one. Rollouts run with the training action limit
(`clip_actions = 1.0`, set in `runner_cfg`); without it the policies' raw outputs
reach the arm and the rollouts do not resemble the evaluation.

![Rollouts on tool 203](docs/figures/rollout_tool203_curve0.gif)

*Tool 203 (tip on the mount axis), curved path 0, one episode per policy
(blind, memory and geometry; training seeds 6, 9 and 8): the memory policy follows
the path to a stable finish; the blind and geometry policies stop after the
first checkpoint.*

![Rollouts on tool 206](docs/figures/rollout_tool206_curve2.gif)

*Tool 206 (tip 11 cm to the side), curved path 2 (seeds 1, 5 and 7): the blind
and memory policies move the tip past the disk without pushing it; the geometry
policy pushes the disk along the whole path but does not bring it to rest. Green:
reference path and its four checkpoints; blue: the disk's trail. Half-rate GIFs;
the full MP4s are attached to the pull request.*

### Study results (protocol v3 and the PointNet ablation)

Protocol v3 (30 November) added the `pointnet` teacher, its two RMA students and
the unseen-family tools 300-307; the ablation (1 December, three batch jobs at
commit `ea20e98`) added `geometry_aug`, `pointnet64_xyz` and `pointnet64`. Every
policy has seeds 1-10, and every final checkpoint (RMA students: `model_299`) is
evaluated on all 32 tools as before. The v2 policies were evaluated again on
the unseen-family tools.

**Success** (mean ± sd over 10 seeds, both path types):

| Policy | Training tools | Held-out tools | Unseen-family tools |
| --- | --- | --- | --- |
| blind | 51.1 ± 15.6 % | 18.1 ± 14.3 % | 13.6 ± 10.0 % |
| memory | 71.7 ± 11.4 % | **54.3 ± 9.6 %** | 39.9 ± 13.6 % |
| geometry | 81.5 ± 5.3 % | 44.4 ± 13.9 % | 18.0 ± 4.5 % |
| pointnet (128 points, normals) | 80.7 ± 5.2 % | 38.9 ± 14.4 % | 32.7 ± 10.6 % |
| rma (LSTM student) | 59.1 ± 7.9 % | 42.8 ± 8.2 % | 31.1 ± 10.4 % |
| rma_tcn (TCN student) | 49.2 ± 4.8 % | 39.6 ± 10.7 % | 28.8 ± 6.5 % |
| geometry_aug | 78.2 ± 5.4 % | **54.3 ± 7.6 %** | 32.4 ± 8.1 % |
| pointnet64_xyz | 82.1 ± 8.0 % | 51.8 ± 8.7 % | **42.1 ± 6.5 %** |
| pointnet64 | **83.8 ± 6.1 %** | 42.8 ± 11.4 % | 30.4 ± 8.6 % |

**Ablation comparisons** (`ABLATION_COMPARISONS`, each changing one setting;
differences in points with a 95 % bootstrap interval over seeds, computed as in
`summarize_path_evals.py --compare`):

| Comparison | Changes | Held-out tools | Unseen-family tools |
| --- | --- | --- | --- |
| geometry_aug − geometry | resampling the points each episode | +9.8 [+0.8, +19.2] | **+14.4 [+8.6, +19.6]** |
| pointnet64_xyz − geometry_aug | PointNet encoder instead of the MLP | −2.5 [−9.3, +4.1] | **+9.7 [+3.8, +16.0]** |
| pointnet64 − pointnet64_xyz | adding the normals | −9.0 [−17.4, −0.7] | **−11.7 [−18.1, −5.3]** |
| pointnet − pointnet64 | 128 instead of 64 points | −3.9 [−14.7, +7.0] | +2.3 [−5.9, +10.3] |

On the training tools no comparison's interval excludes zero (all within 4 points).

- **Resampling** explains most of the geometry MLP's weakness on new families.
  With one fixed cloud per tool, the policy can use the cloud as a tool label.
- **The encoder** matters only on unseen families. On new instances of the
  training kinds, the MLP with resampling does as well as PointNet.
- **The normals hurt** generalization, most of all on the unseen families. They
  explain why v3's `pointnet` (with normals) was no better than `geometry` on
  held-out tools (−5.6 [−17.0, +6.4]).
- **The point count** makes no measurable difference.

The best geometry policy is therefore `pointnet64_xyz`. It is 12.9 points
[+3.0, +22.6] better than v3's `pointnet` on held-out tools and 9.4
[+2.2, +16.7] better on the unseen families. Against `memory` it is level on
held-out tools (−2.5 [−10.4, +4.8]) and on the unseen families (+2.2 [−6.4,
+11.2]), with half the spread over seeds on the latter (sd 6.5 against 13.6).
It is better on the training tools (+10.4 [+2.4, +18.7]).

The policies still fail on different tools. `pointnet64_xyz` succeeds on the
extrapolation tools 202, 204 and 206 in only 3, 14 and 11 % of episodes, and on
unseen tool 304 in 6 %. There, `geometry_aug` (16, 41, 49 %) or `memory` (26,
20, 26 %; 46 % on 304) do better. Seven policies on two tool sets make 4
planned and several further comparisons, so intervals that only just exclude
zero (the held-out effects of resampling and normals) are suggestive, not
settled.

### Study results (follow-up: memory with the shape, RMA from the better teacher)

The follow-up arms (`FOLLOW_UP_ARMS`; 1 December, three batch jobs at commit
`2d63656`) were trained and evaluated like every arm above: seeds 1-10, final
checkpoints (RMA students: `model_299`, from the ten `pointnet64_xyz`
teachers), all 32 tools. `memory`, `pointnet64_xyz`, `rma` and `rma_tcn` are
the runs reported above.

**Success** (mean ± sd over 10 seeds, both path types):

| Policy | Training tools | Held-out tools | Unseen-family tools |
| --- | --- | --- | --- |
| memory | 71.7 ± 11.4 % | 54.3 ± 9.6 % | 39.9 ± 13.6 % |
| pointnet64_xyz | 82.1 ± 8.0 % | 51.8 ± 8.7 % | 42.1 ± 6.5 % |
| memory_pointnet | **88.1 ± 2.6 %** | **72.3 ± 5.4 %** | **56.4 ± 6.4 %** |
| rma_xyz (LSTM student) | 67.1 ± 6.8 % | 44.7 ± 7.0 % | 32.5 ± 9.4 % |
| rma_tcn_xyz (TCN student) | 53.4 ± 6.3 % | 44.7 ± 7.9 % | 30.4 ± 9.8 % |

**Follow-up comparisons** (`FOLLOW_UP_COMPARISONS`; differences in points with a
95 % bootstrap interval over seeds):

| Comparison | Training tools | Held-out tools | Unseen-family tools |
| --- | --- | --- | --- |
| memory_pointnet − pointnet64_xyz | +6.0 [+1.2, +11.0] | **+20.5 [+14.7, +26.5]** | **+14.3 [+9.0, +19.6]** |
| memory_pointnet − memory | **+16.4 [+9.7, +23.5]** | **+18.0 [+11.2, +24.2]** | **+16.5 [+7.8, +25.3]** |
| rma_xyz − rma | +8.0 [+1.6, +13.8] | +1.9 [−4.5, +8.3] | +1.4 [−6.7, +9.7] |
| rma_tcn_xyz − rma_tcn | +4.2 [−0.7, +8.8] | +5.1 [−2.1, +13.2] | +1.6 [−5.4, +8.3] |
| rma_xyz − memory | −4.5 [−12.2, +3.4] | −9.6 [−16.9, −2.9] | −7.4 [−16.8, +2.4] |

- **Memory with the shape is the best policy of the study.** It beats both of
  its parts by 14-20 points on new tools, and with the smallest spread over
  seeds (every seed at least 46 % on the unseen families).
- **It combines what the two know.** On most tools it matches the better parent
  or exceeds both. Extrapolation tool 206 rises to 72 % (memory 26 %,
  `pointnet64_xyz` 11 %), 204 to 37 % (20 and 14 %), and unseen tool 304 to
  41 % (46 and 6 %). Tool 202 stays hard (19 %; memory 26 %), and 301 is the
  hardest for every policy (14 %).
- **It rarely loses the disk.** Episodes that reach no checkpoint fall to 2.5 %
  of held-out episodes (other policies 11-23 %). Its remaining failures are
  mostly larger departures from the path, not near-misses: see the failure
  breakdown in the protocol v4 results.
- **The better teacher helps the RMA students only on the training tools.** On
  held-out and unseen-family tools the gains are under 5 points, and every
  interval includes zero. Both students stay 7-12 points below their teacher on
  new tools, so the loss lies in recovering the shape from the interaction
  history, not in the teacher. The LSTM student does not beat `memory` trained
  end to end with RL (−9.6 points on held-out tools).

These comparisons reuse the runs of v3 and the ablation for the baselines; the
training setup, seeds and evaluation paths are identical, but the runs come
from different jobs.

### Study results (protocol v4)

Two batch jobs on 2 December, at commit `bb5aa52`, after a pilot that ran the
tests and every probe once: 960 confirmation and 1,600 probe evaluations. They
use the existing final checkpoints of `memory`, `pointnet64_xyz` and
`memory_pointnet` (seeds 1-10, no retraining) and the frozen path set. Every
analysis below follows the rules fixed in the protocol v4 section above.

**Confirmation** (success, mean ± sd over 10 seeds, both path types; the two
planned comparisons per set, differences in points with a 95 % bootstrap
interval over seeds):

| Set | memory | pointnet64_xyz | memory_pointnet | memory_pointnet − pointnet64_xyz | memory_pointnet − memory |
| --- | --- | --- | --- | --- | --- |
| 16 held-out tools (400-415) | 37.6 ± 9.8 % | 43.1 ± 6.7 % | **57.9 ± 5.1 %** | **+14.8 [+9.7, +19.6]** | **+20.3 [+13.9, +27.0]** |
| 4 hammers + 4 hooks (500-507) | 34.9 ± 17.7 % | 31.4 ± 10.8 % | **50.4 ± 11.1 %** | **+19.0 [+9.9, +28.1]** | **+15.6 [+2.8, +27.3]** |
| 8 forks, new family (600-607) | 45.8 ± 12.5 % | 36.4 ± 6.5 % | **59.0 ± 7.8 %** | **+22.7 [+16.7, +28.6]** | **+13.2 [+4.8, +22.1]** |

- **Both follow-up claims are confirmed on all three sets.** Every interval
  excludes zero, in the same direction as on the original test tools.
- **The new held-out set is harder than the old one.** `memory_pointnet` reaches
  58 % here against 72 % on tools 200-207. Ten of the 16 new tools lie outside
  the training range on some descriptor, and tools 402 (31 cm long) and 405
  (lever 12.9 cm) fail for every policy.
- **Resampling the tools as well widens the intervals.** This sensitivity check
  (`bootstrap_difference_tools`) is not part of the planned analysis. The lead
  over `pointnet64_xyz` stays above zero on every set (+14.8 [+5.7, +24.0],
  +19.0 [+7.8, +31.6], +22.7 [+9.1, +36.9]). The lead over `memory` stays above
  zero on the held-out set (+20.3 [+9.9, +31.7]) but includes zero on the
  hammers and hooks (+15.6 [−1.5, +32.3]) and on the forks (+13.2 [−1.7,
  +26.7]), with only eight tools in each.
- **Hammers and hooks differ.** Among the four hammers, `memory_pointnet` and
  `memory` are level (31.5 ± 14.4 % against 27.2 ± 17.1 %; +4.3 [−8.9, +17.4]).
  On the hooks, `memory_pointnet` leads clearly (69.4 ± 14.3 % against
  42.5 ± 20.3 %).
- **It rarely loses the disk on the new held-out tools and forks.** Episodes
  that reach no checkpoint: 5.7 % and 6.2 % for `memory_pointnet`, 9.2 % and
  13.8 % for `pointnet64_xyz`, 23.1 % and 21.3 % for `memory`. On the hammers
  and hooks all three lose the disk often (26-39 %).

**Probes** (held-out tools 200-207 and unseen-family tools 300-307; success
under the probe, and the change from the same checkpoints' normal evaluation,
paired by seed, with a 95 % bootstrap interval over the per-seed differences):

| Policy | Probe | Held-out tools | Change | Unseen-family tools | Change |
| --- | --- | --- | --- | --- | --- |
| memory_pointnet | none (normal) | 72.3 % | | 56.4 % | |
| | `cloud_fixed` (wrong shape) | 9.5 % | −62.9 [−67.1, −58.8] | 12.5 % | −43.9 [−48.5, −39.3] |
| | `memory_reset` | 15.2 % | −57.1 [−64.9, −47.9] | 10.1 % | −46.3 [−52.2, −39.4] |
| | `cloud_noise` | 71.6 % | −0.7 [−1.5, +0.0] | 55.8 % | −0.6 [−1.5, +0.3] |
| | `cloud_pose` | 70.8 % | −1.5 [−2.2, −1.0] | 55.3 % | −1.1 [−2.0, −0.2] |
| | `cloud_partial` | 70.7 % | −1.6 [−2.4, −0.8] | 57.3 % | +0.9 [−0.2, +2.2] |
| pointnet64_xyz | none (normal) | 51.8 % | | 42.1 % | |
| | `cloud_fixed` (wrong shape) | 1.5 % | −50.3 [−55.1, −45.3] | 6.4 % | −35.7 [−41.4, −29.8] |
| | `cloud_noise` | 49.7 % | −2.1 [−3.0, −1.3] | 41.2 % | −0.9 [−1.8, −0.1] |
| | `cloud_pose` | 51.0 % | −0.7 [−2.2, +0.7] | 41.2 % | −0.9 [−1.7, −0.1] |
| | `cloud_partial` | 49.5 % | −2.3 [−3.1, −1.5] | 43.8 % | +1.7 [+0.8, +2.6] |
| memory | none (normal) | 54.3 % | | 39.9 % | |
| | `memory_reset` | 2.8 % | −51.4 [−57.9, −46.1] | 2.9 % | −37.0 [−44.9, −29.0] |

- **The shape.** Shown training tool 100's cloud, `memory_pointnet` falls not
  to about `memory`'s level, as the rule anticipated, but far below it (−44.8
  [−51.6, −38.5] points on held-out tools, −27.4 [−36.4, −18.2] on the unseen
  families). It relies on the shape it is told, and a wrong shape misleads it
  more than the interaction can correct.
- **The memory.** With its state cleared every step, `memory_pointnet` falls not
  to about `pointnet64_xyz`'s level but far below it (−36.5 [−45.3, −26.1] and
  −32.0 [−38.9, −23.6] points). It does not fall back to a shape-only policy:
  the history is essential to it.
- **Both together.** Its gain over each parent comes from using the shape and
  the history together, not from either alone.
- **Robust to realistic cloud errors.** 5 mm noise, a 5° and 5 mm mount error,
  or only the side of the tool one camera sees change either shape policy's
  success by at most 2.3 points. Compared descriptively, `memory_pointnet` loses
  no more than `pointnet64_xyz`, except under the wrong shape, where it loses
  12.6 [6.2, 19.2] points more on held-out tools from its higher start.
- **The limit of the shape probe.** `cloud_fixed` shows a wrong but real shape,
  so it cannot tell "needs the shape" from "is misled by a wrong one". A probe
  with no shape information would separate the two; it is not part of protocol
  v4.

The contact check of the 32 confirmation tools (pilot, native MuJoCo against
MuJoCo Warp) gave a median final disk-position difference of 0.11 cm over 96
pushes, 84 of them within 1 cm. Tools 401, 404, 406, 407, 413, 501, 505, 507
and 605 had at least one push differing by more than 1 cm, most of all 406
(10.9 cm) and 407 (9.3 cm); per-tool results for these are read with that in
mind.

**Failure breakdown** (descriptive, after the protocol v4 runs). Each failed
episode of `memory_pointnet` is classified by its maximum cross-track error
and the checkpoints it reached. A near-miss reaches all four checkpoints and
leaves the path by at most 3.0 cm, just past the 2.5 cm limit. Shares of all
episodes:

| Set | Success | Near-miss (≤ 3.0 cm) | 3.0-3.5 cm | Off the path > 3.5 cm | Disk lost or checkpoints missed | No stable finish |
| --- | --- | --- | --- | --- | --- | --- |
| Training tools | 88.1 % | 4.1 % | 1.1 % | 5.1 % | 0.9 % | 0.7 % |
| Held-out tools (200-207) | 72.3 % | 5.7 % | 1.6 % | 14.7 % | 4.6 % | 1.1 % |
| Unseen-family tools (300-307) | 56.4 % | 7.2 % | 3.5 % | 24.6 % | 5.9 % | 2.4 % |
| Confirmation held-out (400-415) | 57.9 % | 6.9 % | 2.7 % | 22.8 % | 8.4 % | 1.3 % |
| Confirmation hammers and hooks (500-507) | 50.4 % | 2.9 % | 0.7 % | 5.9 % | 38.1 % | 2.0 % |
| Confirmation forks (600-607) | 59.0 % | 7.6 % | 3.4 % | 16.9 % | 11.2 % | 1.9 % |

- **Near-misses are a minority of the failures:** 16-21 % on new tools, about a
  third on the training tools, 6 % on the hammers and hooks. The main failure
  on new tools is leaving the path by more than 3.5 cm; on the hammers and
  hooks it is losing the disk.
- **They depend on the tool, not on chance.** The 16 of 64 tools with the most
  near-misses hold 45 % of them (16 of 64 is 25 %), and a tool's near-miss rate
  agrees between seeds 1-5 and 6-10 (Spearman 0.86). The rate does not follow
  length or lever arm (|ρ| ≤ 0.10); it is highest for flat or wide heads
  (prism, plate and fork, 8-9 % of episodes) and lowest for sphere and box
  heads (3-4 %), which points to the contact geometry.

### Study results (protocol v5)

Six batch jobs on 3 December at commit `9db56fe` (17a-17f), after a pilot that
built the 1,024-tool bank, recorded its contact starts and ran short training
runs. Each new arm has seeds 1-3; the 16-tool arms are the existing runs (seeds
1-10). In the contact-start recording, 28 of the 578 newly recorded tools (4.8 %)
kept fewer than 25 % valid starts and train from the fixed pose only, and 10 of
the 256 tools recorded for the natural 256-tool bank (3.9 %).

**Success on the test tools** (mean ± sd over seeds, both path types; all 48 =
held-out 200-207, unseen families 300-307 and the 32 confirmation tools; out of
range = the 14 test tools longer, or with a longer lever arm, than any of the 16
training tools):

| Arm | Seeds | All 48 | Held-out | Unseen families | Conf. held-out | Conf. hammers/hooks | Conf. forks | Out of range | Training 100-115 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| memory_pointnet, 16 tools | 10 | 59.0 ± 3.8 % | 72.3 % | 56.4 % | 57.9 % | 50.4 % | 59.0 % | 30.8 % | 88.1 % |
| memory_pointnet, 64 tools | 3 | 78.0 ± 7.7 % | 90.9 % | 70.8 % | 75.8 % | 72.8 % | 81.6 % | 62.8 % | 86.0 % |
| memory_pointnet, 256 tools | 3 | 76.0 ± 4.2 % | 88.0 % | 66.6 % | 71.7 % | 76.8 % | 81.4 % | 58.6 % | 86.0 % |
| memory_pointnet, 1,024 tools | 3 | 78.7 ± 8.0 % | 89.6 % | 72.8 % | 81.2 % | 64.8 % | 82.8 % | 72.0 % | 85.1 % |
| memory_pointnet, stretched 256 | 3 | **82.1 ± 3.8 %** | 87.0 % | 76.7 % | 80.3 % | 85.6 % | 82.7 % | **73.3 %** | 81.9 % |
| pointnet64_xyz, 16 tools | 10 | 41.3 ± 2.5 % | 51.8 % | 42.1 % | 43.1 % | 31.4 % | 36.4 % | 13.7 % | 82.1 % |
| pointnet64_xyz, 256 tools | 3 | 75.8 ± 5.8 % | 88.3 % | 69.4 % | 77.3 % | 56.1 % | 86.2 % | 56.8 % | 89.1 % |
| memory, 16 tools | 10 | 41.7 ± 11.4 % | 54.3 % | 39.9 % | 37.6 % | 34.9 % | 45.8 % | 16.0 % | 71.7 % |
| memory, 256 tools | 3 | 61.0 ± 9.1 % | 76.4 % | 49.4 % | 53.3 % | 69.3 % | 64.1 % | 37.5 % | 64.1 % |

**Planned comparisons** (`SCALING_COMPARISONS`, differences in points, 95 %
bootstrap interval over seeds):

| Comparison | Tools | Difference |
| --- | --- | --- |
| memory_pointnet 1,024 − 16 | all 48 | **+19.7 [+10.9, +26.0]** |
| memory_pointnet 256 − 16 | all 48 | **+17.0 [+12.4, +21.3]** |
| memory_pointnet 64 − 16 | all 48 | **+19.0 [+11.4, +25.9]** |
| memory_pointnet stretched − natural 256 | out of range (14) | **+14.7 [+5.6, +23.8]** |
| memory_pointnet stretched − natural 256 | all 48 | **+6.1 [+1.0, +11.2]** |
| pointnet64_xyz 256 − 16 | all 48 | **+34.5 [+28.2, +39.0]** |
| memory 256 − 16 | all 48 | **+19.3 [+9.3, +30.2]** |

Each size arm's lead over 16 tools also excludes zero on every one of the five
test sets separately (+10 to +26 points). The ranking check, on all 48 test tools:

| Pair | At 16 tools | At 256 tools | Change |
| --- | --- | --- | --- |
| memory_pointnet − pointnet64_xyz | +17.7 | +0.3 | **−17.4 [−24.4, −10.3]** |
| memory_pointnet − memory | +17.3 | +15.1 | −2.3 [−14.3, +8.8] |
| pointnet64_xyz − memory | −0.3 | +14.8 | **+15.2 [+2.6, +26.6]** |

- **More training tools help a lot, and the gain is reached by 64 tools.** From
  16 to 64 tools, success on all test tools rises by 19 points (held-out tools
  to about 90 %, the forks from 59 to 82 %); 256 and 1,024 tools are no better
  than 64 within the intervals. By the read-outs fixed in advance, later method
  comparisons should use a bank of at least 64 tools.
- **The long-tool failures were missing coverage.** The stretched bank lifts the
  out-of-range tools by 15 points at the same bank size and is the best arm on
  all 48 test tools; this is a gap in the training tools, not a limit of the
  controller or the physics.
- **The ranking changes.** With 256 tools, being told the shape alone
  (`pointnet64_xyz`) is as good as `memory_pointnet`, and memory alone falls
  15 points behind both. With 16 tools, the memory mostly made up for a shape
  encoder that could not yet generalize. `memory_pointnet` keeps a clear lead
  only on the confirmation hammers and hooks (76.8 against 56.1 %).
- **The 16 training tools lose little.** `memory_pointnet` scores 86 % on them
  with 64 or 256 tools against 88 % when they were the whole bank; memory alone
  drops from 72 to 64 %.
- **Three seeds per new arm.** A bootstrap over three seeds understates the
  spread, so the smallest effects (for example the unseen families at 64 tools,
  +14.4 [+0.6, +26.8]) are weak; the large ones stand.

### Study results (protocol v6)

Three batch jobs on 3 December at commits `cb017e8` (18a, 18b) and `daa2832`
(18c), on the three 256-tool arms of v5, seeds 1-3. 18b stopped at the
`cloud_support` probe: three of the 16 probe tools (200, 203, 305) have their
head mounted directly on the flange and no support to show. The fix (`daa2832`)
leaves such a tool out of that probe and compares the probe with the normal
evaluation on the 13 remaining tools; 18c ran it, the critical points and the
summary on a 1/7 MIG slice of a B200 (MuJoCo Warp runs there unchanged).

**How much history the memory uses** (change in success from the same
checkpoints' normal evaluation when the recurrent state is cleared every k
steps, paired by seed; held-out / unseen-family tools, points):

| Memory kept | memory_pointnet | memory |
| --- | --- | --- |
| 1 step (`memory_reset`) | −80.0 / −58.2 | −76.0 / −48.1 |
| 5 steps (0.1 s) | −36.8 / −34.0 | −55.3 / −39.0 |
| 10 steps (0.2 s) | −11.4 / −13.3 | −34.1 / −25.2 |
| 25 steps (0.5 s) | −2.9 / −2.4 | −11.5 / −9.0 |
| 50 steps (1 s) | −1.0 / −1.1 | −4.2 / −2.7 |
| 100 steps (2 s) | −0.6 / −0.6 | −1.5 / −0.8 |

- **Told the shape, the memory needs about half a second of history; inferring
  it, one to two seconds.** Beyond 2 s nothing in the 10 s episode matters.
- **Both still depend on the memory.** Cleared every step, `memory_pointnet`
  falls from 88 % to 8 % on the held-out tools (16 tools: from 72 to 15 %).

**Which part of the tool the shape input is read from** (change in success
under each region probe; held-out / unseen-family tools, points):

| Points shown | memory_pointnet | pointnet64_xyz |
| --- | --- | --- |
| whole surface, new draw (`cloud_resample`, control) | −0.7 / +1.2 | +0.1 / +3.1 |
| head only | −0.5 / +2.3 | −10.6 / +1.5 |
| tip only (last 2 cm) | −3.4 / +1.9 | −14.3 / +3.9 |
| all but the tip | −1.7 / +1.0 | −0.9 / +0.2 |
| support only (13 tools with a support) | **−18.3 / −26.1** | **−37.3 / −40.0** |
| wrong tool's shape (`cloud_fixed`) | −75.4 / −51.5 | −83.9 / −56.1 |

- **The head is the part that matters.** Shown only the support, the shape-only
  policy loses about 40 points; shown only the head or the tip, it keeps most of
  its success (the held-out tools lose 11-14 points). `memory_pointnet` loses
  about half as much without the head: the interaction makes up part of it.
- **Critical points are not importance.** PointNet's max-pooled channels (`point_importance.py`,
  48 test tools, 32 clouds each) are won by support points about twice as often
  as their share of the points (enrichment 1.86-2.00, against 1.26-1.31 for
  untrained encoders) and by head points less often (0.71-0.80 against
  1.05-1.08). Training moved much of the shape code onto the support, but the
  actions depend on the head: the region probes, not the critical points, say
  what the policy uses.

**Which tool properties favour memory or the shape** (200 new tools 6000-6199,
32 paths per type; `analyze_tool_features.py`). Success: `pointnet64_xyz`
84.5 %, `memory_pointnet` 81.2 %, `memory` 65.3 %.

- **Reaching far to the side is hard for every policy, most for memory.**
  Success falls with tip offset (Spearman −0.68 for memory, −0.52 and −0.41 for
  the shape policies), lever arm and the number of parts.
- **Where memory and the shape split** (regression tree, leaves of at least 20
  tools): on simple tools (at most 6 parts, lever arm up to 3 cm) memory is as
  good as the shape (88-92 %); on tools with more than 6 parts the shape leads
  by 34 points (up to 18.8 cm long, 81 tools) and 17 points (longer, 53 tools).
  Memory falls to 40 % on multi-part tools whose tip is more than 8.2 cm off the
  axis.
- **No tool property separates the two shape policies** (rank correlations near
  zero, regression R² 0.09); `memory_pointnet` leads only on the heaviest tools
  (over 215 g, +4 points, 22 tools).
- **Groups of similar tools** (k-means, 4 clusters): compact tools (7.9 cm long,
  tip 1 cm off the axis, 71 tools) 87-91 % for all three; large heavy tools
  (21 cm, lever arm 14 cm, 28 tools) 73-75 % for the shape policies and 49 % for
  memory; scoops 85 % shape only against 52 % memory. Plates and crosses are
  the hardest heads for every policy.

**When the memory holds the tool** (ridge regression from the LSTM hidden state
to each descriptor, cross-validated across the 200 tools, against the same
regression from the observed state alone; `analyze_hidden_state.py`):

| Time (s) | 0 | 0.2 | 0.6 | 1 | 2 | 9.8 |
| --- | --- | --- | --- | --- | --- | --- |
| memory: length R², hidden (observed) | 0.67 (0.66) | 0.86 (0.06) | 0.92 (0.95) | 0.92 (0.97) | 0.87 (0.96) | 0.72 (0.70) |
| memory: tip offset R², hidden (observed) | 0.27 (0.27) | 0.36 (0.37) | 0.52 (0.50) | 0.55 (0.55) | 0.54 (0.57) | 0.43 (0.38) |
| memory_pointnet: tip offset R², hidden (observed) | 0.92 (0.27) | 0.69 (0.44) | 0.58 (0.51) | 0.53 (0.50) | 0.48 (0.45) | 0.45 (0.33) |

- **The observed state already gives much of the tool away.** Its length is
  read from the current observation alone with R² 0.66 at the first step and
  0.95 after 0.6 s, the lever arm and tip offset with about 0.5; the start
  posture is chosen per tool, and the arm's state shows it. Memory's hidden
  state holds no more than that: this probe finds no shape information built up
  from the interaction beyond what the policy currently observes.
- **`memory_pointnet` starts with the told shape in its memory** (tip offset R²
  0.92), but it fades towards the observed-state level within a second.
- **Tip width is read from neither** (R² below zero).
- **Open question.** Memory may recognise the tool partly from its start
  posture, not only from the pushing; clearing its state still drops it to
  about 1 %, so the history matters to it. Training and evaluating from one
  start posture for every tool would separate the two.

The v6 jobs used about 5.8 B200 GPU-hours: 18a 3.75 (full GPU), 18b 1.9 (full
GPU, until the failure), 18c 0.15 (MIG slice). Evaluating one tool per process
spends most of each run on building the scene, so the GPU sat mostly idle;
later evaluations run on a MIG slice.

### Study results (protocols v7 and v8)

Batch jobs on 1/7 MIG slices of a B200: v7 (19a, 19b) on 4 December at
`6a88877`, v8 (20a, 20b) on 5 December at `b45afd0`; the three 256-tool arms of
v5, seeds 1-3. v7's shared start sat 15.9 cm above the standard posture, v8's
12.5 cm (set by tool 6082; the training tools start at most 13.1 cm up). v8
leaves out the three tools that need more (202, 402, 6063), so it evaluates 46
test tools (16 of them normally start raised) and 199 analysis tools. The v8
jobs used about 0.36 GPU-hours.

**Does a policy read the tool from its start?** (success over all test tools,
normal → shared start, change and change beyond the control's, points, 95 %
bootstrap over seeds)

| Arm | v7 (15.9 cm) | v7 beyond control | v8 (12.5 cm) | v8 beyond control |
| --- | --- | --- | --- | --- |
| pointnet64_xyz (control) | 75.8 → 28.1 %, −47.6 | | 77.6 → 52.0 %, −25.7 [−33.2, −13.3] | |
| memory_pointnet | 76.0 → 46.5 %, −29.5 | +18.1 [+7.8, +28.5] | 77.4 → 56.3 %, −21.1 [−29.9, −13.1] | +4.6 [−7.8, +15.9] |
| memory | 61.0 → 11.8 %, −49.2 | −1.5 [−12.1, +9.0] | 62.3 → 20.0 %, −42.2 [−46.5, −33.7] | **−16.6 [−28.8, −5.7]** |

- **Most of v7's loss was the unfamiliar height.** Within the training range
  the control loses half as much (−25.7 against −47.6), and `memory_pointnet`'s
  advantage over it shrinks to an interval that includes zero.
- **Within the range, `memory` loses beyond the control.** On the tools that
  normally start in the standard posture it falls from 65.0 to 14.2 %, 17.4
  points beyond the control [−32.9, −4.9]; on the tools whose own start is
  raised, from 57.1 to 31.0 %, 14.9 beyond [−25.1, −1.3].
- **The fixed read-out is met only in part.** The first condition holds (a loss
  beyond the control on the standard-start tools, interval excluding zero), the
  second does not: a tool's loss beyond the control barely depends on how far
  the shared start sits above its own (Spearman rho −0.23, p = 0.12, 46 tools;
  `memory_pointnet` +0.09, p = 0.56). `memory` depends on its start, but the
  data do not show it being misled in proportion to the lift.

**When the memory holds the tool, with every start alike** (`memory`, v8,
out-of-fold R², hidden state (observed state alone)):

| Time (s) | 0 | 0.6 | 1 | 2 | 4 | 9.8 |
| --- | --- | --- | --- | --- | --- | --- |
| length | −0.02 (−0.02) | 0.29 (0.51) | 0.71 (0.72) | 0.76 (0.75) | 0.81 (0.83) | 0.66 (0.61) |
| lever arm | −0.01 (−0.01) | −0.06 (0.21) | 0.28 (0.33) | 0.32 (0.34) | 0.37 (0.38) | 0.28 (0.24) |
| tip offset | −0.01 (−0.01) | −0.01 (0.22) | 0.29 (0.32) | 0.33 (0.34) | 0.38 (0.38) | 0.29 (0.24) |
| mass | −0.02 (−0.02) | −0.37 (0.13) | 0.02 (0.18) | 0.10 (0.16) | 0.14 (0.19) | 0.11 (0.12) |

- **With one start for all, nothing tells the tools apart at first** (length
  R² −0.02, against 0.66 from the observation alone with each tool's own start
  in v6). From the pushing, the length becomes readable after about a second
  (v7: 0.60 at 1 s, 0.70 at 2 s).
- **The hidden state never holds more than the observed state shows**; at
  0.6 s it holds less. Tip width is read from neither (R² below zero). The
  0.2 s fit breaks down for the hidden and the observed state alike (R² −11 to
  −31) and is left out.
- **Reading.** The start posture is `memory`'s only early cue to the tool; the
  shared start removes it, and until about a second of contact the policy has
  nothing to go on, whereas the shape arms are told the tool from the first
  step. This R² cannot show a wrong length held alike for every tool under the
  shared start; it measures only whether the tools are told apart.

### Study results (protocol v9)

Batch jobs 21a-21c on 1/7 MIG slices of a B200 on 5 December at `2856e6d`; the
three 256-tool arms of v5, seeds 1-3, on the 30 test tools whose own start is the
standard posture (normal success: `memory_pointnet` 78.2 %, `pointnet64_xyz`
77.9 %, `memory` 65.0 %). The jobs used about 0.55 GPU-hours.

**Height or any unfamiliar start?** (change from the normal start, points, 95 %
bootstrap over seeds)

| Arm | raise 3 cm | raise 6 cm | raise 9 cm | back 3 cm | back 6 cm | back 9 cm |
| --- | --- | --- | --- | --- | --- | --- |
| pointnet64_xyz (control) | +0.0 [−1.5, +1.0] | −6.6 [−12.7, −1.4] | −26.0 [−38.4, −15.2] | −0.6 [−1.8, +0.3] | −3.8 [−9.7, +1.5] | −12.6 [−21.9, −7.2] |
| memory_pointnet | −2.0 [−5.5, +2.3] | −6.8 [−13.7, −0.6] | −16.2 [−27.4, −10.4] | −0.4 [−0.7, +0.1] | −4.7 [−10.1, −1.6] | −10.5 [−17.4, +1.9] |
| memory | −21.6 [−51.6, +1.7] | −21.8 [−27.3, −12.3] | −37.9 [−47.9, −30.0] | −1.7 [−5.0, +1.0] | −10.4 [−17.2, −5.4] | −15.8 [−18.3, −12.8] |

Height-specific change (raise minus move back) beyond the control's:

| Arm | 3 cm | 6 cm | 9 cm | mean |
| --- | --- | --- | --- | --- |
| memory_pointnet | −2.3 [−6.1, +2.0] | +0.8 [−11.8, +13.1] | +7.7 [−7.4, +25.5] | +2.1 [−7.0, +11.8] |
| memory | −20.6 [−52.7, +5.4] | −8.6 [−25.0, +7.8] | −8.6 [−24.7, +9.1] | −12.6 [−29.7, +4.5] |

- **The fixed read-out is not met.** `memory`'s mean height-specific change
  beyond the control has an interval that includes zero, and it is no larger at
  9 cm than at 3 cm. By the rule fixed before the runs, v8's loss reads as a
  general sensitivity to an unfamiliar start.
- **The point estimates lean towards the height, but three seeds cannot show
  it.** Beyond the control, `memory`'s raises cost 21.7, 15.2 and 11.8 points, its
  moves back 1.1, 6.6 and 3.2; only the 6 cm raise has an interval excluding
  zero. At 3 cm the seeds disagree (interval −52 to +2; with three seeds its ends
  lie near the worst and the best seed).
- **Every arm is sensitive to an unfamiliar start.** 3 cm costs the shape arms
  nothing, 9 cm costs 10-26 points, and at 9 cm the raise costs even the control
  more than the move back (height-specific −13.4 [−31.2, −2.5]).
  `memory_pointnet` shows no height effect beyond the control.

**Were the runs still improving at 1,000 iterations?** (training success on
each bank's training episodes, %, mean over seeds; gain from iterations 700-799
to 900-999; seeds gaining more than 3 points)

| Arm | 700-799 | 900-999 | Gain | Still rising |
| --- | --- | --- | --- | --- |
| memory_pointnet, 256 tools | 83.9 | 86.8 | +2.9 | 1/3 |
| memory_pointnet, stretched 256 | 81.3 | 85.2 | +3.9 | 1/3 |
| pointnet64_xyz, 256 tools | 83.4 | 89.2 | +5.8 | 2/3 |
| memory, 256 tools | 74.2 | 77.7 | +3.4 | 1/3 |

- The curves flatten after about 800 iterations; 5 of the 12 seeds still gain
  more than 3 points over the last 200. This is success on the training tools
  and says nothing direct about the test tools.

**Where the episodes fail** (all 48 test tools, shares of all episodes, %, mean
over seeds of per-seed means over tools; near-miss: failed with a maximum
cross-track of 2.5-3.0 cm and every checkpoint reached; 2.5-3.5 cm: the other
failures in that band; short: within 2.5 cm but a checkpoint missed)

| Arm | Success | Near-miss | 2.5-3.5 cm | > 3.5 cm | Short | No stable finish |
| --- | --- | --- | --- | --- | --- | --- |
| memory_pointnet, stretched 256 | 82.1 | 6.5 | 4.4 | 2.9 | 2.8 | 1.3 |
| memory_pointnet, 256 tools | 76.0 | 6.2 | 5.0 | 5.9 | 5.9 | 1.0 |
| pointnet64_xyz, 256 tools | 75.8 | 3.6 | 3.1 | 3.3 | 12.8 | 1.5 |
| memory, 256 tools | 61.0 | 5.9 | 6.4 | 6.0 | 19.6 | 1.1 |

- **The best policy fails by small margins.** Of the stretched bank's 17.9 %
  failed episodes, 10.9 points stay within 3.5 cm of the path (near-misses alone
  are 36 % of its failures); short and far off the path are 2.8 and 2.9 points.
  What remains is tracking precision, not the tool.
- **The other arms stall on unfamiliar tools.** For `pointnet64_xyz` and `memory`,
  short episodes are about half of the failures, most of them on the confirmation
  unseen-family tools (`pointnet64_xyz` 33.8 %) and the 14 tools outside the
  training range (22.5 %; `memory` 37.1 %). On the stretched bank they are 4.6 and
  4.5 %.

### Study results (protocol v10)

Training jobs 22a-22c on full B200s and evaluation jobs 23a-23c on 1/7 MIG
slices on 5 December at `7802bf3`, then the analysis (job 24, 6 December):
`memory_pointnet` on the stretched 256-tool bank, seeds 1-3 per arm, against
v5's stretched runs (82.1 % on all 48 test tools; between `9db56fe` and `7802bf3`
the training setup changed only by the two new options). The jobs used about
9 GPU-hours, almost all of it training. The comparisons average both path types
per seed over each set's tools, as in v5, with `summarize_path_evals.py`'s
bootstrap.

**Success on the test tools** (mean ± sd over seeds, both path types; sets as in
v5's table)

| Arm | All 48 | Held-out | Unseen families | Conf. held-out | Conf. hammers/hooks | Conf. forks | Out of range | Training 100-115 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline (v5, stretched 256) | 82.1 ± 3.8 % | 87.0 % | 76.7 % | 80.3 % | 85.6 % | 82.7 % | 73.3 % | 81.9 % |
| privileged critic | 86.2 ± 1.0 % | 92.5 % | 86.0 % | 84.6 % | 78.8 % | 90.4 % | 77.4 % | 90.4 % |
| tolerance curriculum | 87.0 ± 2.8 % | 94.0 % | 84.3 % | 87.1 % | 79.9 % | 89.8 % | 80.2 % | 90.4 % |
| both | **89.4 ± 1.7 %** | 94.4 % | 89.8 % | 88.1 % | 83.2 % | 92.7 % | 81.6 % | 92.3 % |

**Each arm minus the baseline** (points; planned: 95 % bootstrap over seeds;
sensitivity: resampling seeds and tools)

| Arm | All 48 (planned) | All 48, seeds and tools | Held-out | Unseen families | Conf. hammers/hooks | Out of range | Training 100-115 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| privileged critic | **+4.1 [+1.1, +8.3]** | [−1.2, +8.9] | +5.5 [+3.0, +8.1] | +9.3 [+4.3, +14.3] | −6.8 [−10.3, −3.4] | +4.1 [−3.1, +11.5] | +8.5 [+4.3, +12.6] |
| tolerance curriculum | **+4.9 [+0.8, +9.2]** | [−0.1, +10.3] | +7.0 [+4.7, +9.3] | +7.6 [−0.1, +14.6] | −5.7 [−11.5, −0.5] | +6.9 [+1.5, +14.1] | +8.5 [+4.2, +12.8] |
| both | **+7.3 [+3.8, +11.2]** | [+2.3, +12.2] | +7.4 [+5.7, +9.4] | +13.1 [+8.2, +16.1] | −2.4 [−9.1, +5.8] | +8.3 [+1.4, +15.8] | +10.4 [+7.1, +13.2] |

**Where the episodes fail** (all 48 test tools, shares of all episodes, %;
categories as in v9)

| Arm | Success | Near-miss | 2.5-3.5 cm | > 3.5 cm | Short | No stable finish | Near-misses of failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline (v5) | 82.1 | 6.5 | 4.4 | 2.9 | 2.8 | 1.3 | 36 % |
| privileged critic | 86.2 | 5.3 | 3.1 | 2.4 | 2.2 | 0.8 | 38 % |
| tolerance curriculum | 87.0 | 4.8 | 2.8 | 2.2 | 2.1 | 1.1 | 37 % |
| both | 89.4 | 3.9 | 2.4 | 1.9 | 1.8 | 0.6 | 37 % |

- **All three arms help by the fixed read-out.** Each arm's interval on all 48
  test tools excludes zero. For the critic and the curriculum alone the lower ends
  lie near zero (+1.1, +0.8), and with the tools resampled too their intervals
  include it; only both together stay clear of zero either way (+7.3 points,
  89.4 %, the best result so far). Three seeds per arm: the sizes are rough.
  Read the critic and the curriculum alone as likely small gains, not
  established ones, and the combination as the one result that holds under
  both intervals; more seeds would be needed to rank the two changes.
- **The near-miss share fell, but so did every other failure.** Near-misses drop
  from 6.5 to 5.3, 4.8 and 3.9 % of episodes, which meets the mechanism check.
  But they remain about 37 % of the failures in every arm: the arms shrink all
  failure categories in proportion rather than turning near-misses into
  successes in particular.
- **The gain is general, not specific to the test tools.** Success on the 16
  training tools rises as much (+8.5 to +10.4), and training success over the last
  100 iterations is 90-91 % against 85.2 %. The curriculum's worlds end training
  near the 2.5 cm rule (mean level 3.85 of 4 over the last 100 iterations).
- **The confirmation hammers and hooks are the exception.** There the baseline was
  unusually strong (85.6 %), and the critic and curriculum arms lose 6.8 and 5.7
  points (intervals exclude zero); both together lose 2.4 (interval includes
  zero). These 8 tools are the only set where no arm improves.

### Study results (protocol v11)

Evaluation jobs 25a-25d on 1/7 MIG slices on 5-6 December at `791f290`: the
nine object probes on the 48 test tools for v5's three 256-tool arms and v10's
best arm, seeds 1-3, scenario seed 2002, 128 episodes per path. Each probe is
compared with the same checkpoints' normal evaluation on the same tools. The
analysis ran in job 25d (`outputs/analysis_v11/objects.txt`). The four jobs used
about 2 GPU-hours. The policies were trained only with the 3 cm, 100 g disk and
are not told which object they push, so this measures zero-shot transfer.

**Change in success from the normal evaluation** (points, both path types,
paired by seed, 95 % bootstrap; tools that would start touching a larger object
are left out of both evaluations; in brackets: success under the probe)

| Probe | Tools | memory_pointnet | pointnet64_xyz | memory | v10 both |
| --- | --- | --- | --- | --- | --- |
| normal success | 48 | 76.0 % | 75.8 % | 61.0 % | 89.4 % |
| disk 2 cm | 48 | **−21.0** (55.0) | **−20.5** (55.3) | **−20.8** (40.1) | **−26.1** (63.3) |
| disk 4 cm | 44 | −0.1 (77.0) | +1.4 (78.0) | +2.3 (65.5) | +1.7 (90.8) |
| 50 g | 48 | −3.7 | −3.1 | −3.1 | −4.2 |
| 300 g | 48 | +4.3 | +2.0 | +3.3 | +4.0 |
| friction 0.4 | 48 | **−12.2** | **−12.2** | **−12.9** | **−10.7** |
| friction 1.5 | 48 | −3.8 | −1.5 | −5.8 | −6.5 |
| square | 48 | −4.4 | −2.1 | −3.5 | −3.9 |
| rectangle 2:1 | 46 | −8.4 | −3.9 | −8.7 | −5.4 |
| hexagon | 47 | −1.4 | −0.6 | −2.3 | −1.7 |
| *group size* | | −10.5 | −9.6 | −9.3 | −12.2 |
| *group physics* | | −3.8 | −3.7 | −4.6 | −4.4 |
| *group shape* | | −4.8 | −2.2 | −4.8 | −3.7 |

Every interval excludes zero except the 4 cm disk for `memory_pointnet` and
`pointnet64_xyz`.

**Memory question** (`memory_pointnet`'s change minus `pointnet64_xyz`'s;
bootstrap over each policy's seeds): shape group (primary) **−2.6 [−3.2, −1.9]**,
size −1.0 [−4.7, +2.7], physics −0.1 [−1.0, +0.7]. Per probe the intervals exclude
zero for the rectangle (−4.5), square (−2.3), hexagon (−0.9), friction 1.5 (−2.3)
and 300 g (+2.3).

- **The policies transfer to some objects and not to others.** A larger disk costs
  nothing, and the hexagon, the 50 g disk and the square cost 1-4 points. A
  smaller disk costs 21-26 points and a slippery one 11-13, in every arm. A likely
  reading, not tested here: the policy sees only the centre, so with a 2 cm disk
  the rim is 1 cm further from the tool than it learnt, and a slippery disk keeps
  sliding after a push. The heavier disk helps every arm (+2 to +4).
- **The memory does not help with an unannounced object; by the fixed read-out the
  answer is no.** On shapes, `memory_pointnet` loses 2.6 points more than the
  shape-only control, mostly on the rectangle (8.4 against 3.9). Memory alone
  (`memory`) loses as much as `memory_pointnet` (4.8). So the history the policies
  use to adapt to a tool does not carry over to an object that turns when pushed;
  if anything, the memory arms are more fitted to the disk.
- **v10's best arm stays the best under every probe** (63-93 %), but loses about as
  much as v5's `memory_pointnet`: descriptively −1.7 [−3.8, +0.5] points more on
  size, −0.5 [−1.1, +0.2] on physics, and +1.1 [+0.7, +1.5] less on shape. Its gains
  come from better pushing, not from more robustness to the object.
- **Three seeds per arm.** A bootstrap over three values gives narrow intervals
  that understate the uncertainty, so read differences of 1-2 points with care.
  The large effects (2 cm disk, friction 0.4, rectangle) are clear in every arm.

### Study results (protocol v12)

Job 26a on a 1/7 MIG slice on 7 December at `8419e5a`: the 48 new tools, four arms,
seeds 1-3, scenario seed 2002, 128 episodes per path type (576 evaluations, about 0.25
GPU-hours with the videos). The analysis ran in the same job
(`outputs/analysis_v12/novel_tools.txt`). Nothing was trained.

![Success per group of new tools](docs/figures/story/6_new_tools.png)

**Success per group** (%, both path types, mean ± sd over seeds)

| Arm | Control (8) | New heads (16) | New structure (12) | Everyday (12) | All 40 new |
| --- | --- | --- | --- | --- | --- |
| v10 best | 92.7 ± 0.6 | 83.7 ± 3.7 | 89.3 ± 0.8 | 89.3 ± 1.2 | 87.1 |
| stretched | 86.3 ± 2.8 | 76.6 ± 4.3 | 78.1 ± 5.7 | 79.7 ± 3.3 | 78.0 |
| pointnet64_xyz | 87.7 ± 4.7 | 74.1 ± 5.8 | 67.4 ± 7.8 | 80.5 ± 9.2 | 74.0 |
| memory | 68.2 ± 11.9 | 54.7 ± 9.6 | 67.8 ± 15.3 | 63.9 ± 15.4 | 61.4 |

**New group minus control** (points, 95 % bootstrap over seeds and tools)

| Arm | New heads | New structure | Everyday |
| --- | --- | --- | --- |
| v10 best | **−8.9 [−18.3, −1.3]** | −3.4 [−8.4, +1.7] | −3.4 [−9.7, +2.3] |
| stretched | −9.8 [−20.6, +0.2] | −8.2 [−20.6, +3.3] | −6.6 [−15.4, +2.2] |
| pointnet64_xyz | −13.6 [−31.1, +5.9] | −20.3 [−41.2, +2.1] | −7.2 [−23.9, +12.1] |
| memory | −13.5 [−34.9, +9.5] | −0.4 [−23.4, +21.4] | −4.2 [−26.5, +16.4] |

**Success per family** (%, 4 tools each, descriptive)

| Arm | Ring | Rake | Notch | Star | Two arms | Side arm | Loop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v10 best | 85.5 | 68.9 | 93.1 | 87.5 | 89.5 | 90.3 | 88.2 |
| stretched | 73.8 | 69.8 | 89.5 | 73.2 | 74.3 | 86.7 | 73.3 |
| pointnet64_xyz | 78.4 | 48.2 | 91.5 | 78.4 | 44.7 | 73.4 | 84.0 |
| memory | 29.5 | 46.4 | 85.0 | 57.9 | 57.6 | 80.6 | 65.1 |

- **The best policy carries over to most tools unlike the training ones.** It reaches
  87.1 % on the 40 new tools and at least 80 % on 33 of them. By the fixed read-out only
  the new heads are harder than the control. For new structures and everyday tools a
  loss is not established, which is not proof that there is none: the intervals reach
  −8 and −10 points.
- **v10's gain holds, and it is robust.** v10's best minus the stretched-bank policy on
  the 40 new tools: **+9.1** points, [+6.8, +11.8] over seeds and [+4.8, +13.4] over
  seeds and tools. In the new heads alone, the second interval includes zero
  ([−1.1, +15.3]).
- **Rakes are the weak spot.** Tools 7202 and 7203 reach 55 % and 48 % with the best
  policy, and v10's training did not help on rakes (68.9 against 69.8 %). The other three
  new heads are at 86-93 %. Among the everyday tools the hoe and the squeegee are lowest
  (73 % each). Why these fail was not analysed.
- **Shape distance does not predict success** (rank correlation over the 48 tools: −0.07
  for v10's best, p = 0.65; −0.26 for `pointnet64_xyz`, p = 0.07). The furthest family,
  two arms, is at 89.5 %. The distance is coarse, so this does not say that shape does
  not matter.
- **For the three other arms no group is harder by the fixed read-out, but their
  intervals are wide.** `pointnet64_xyz` drops most in the point estimates (two arms
  44.7 %). It was trained on another bank than v10's best and the stretched policy, so
  this is no clean test of memory.
- **Simulation accuracy.** In the contact check of the 48 tools (native MuJoCo against
  MuJoCo Warp, 144 scripted pushes) the median difference in the final disk position was
  0.15 cm, and 17 pushes on 14 tools differed by more than 1 cm (7001, 7006, 7007, 7101,
  7102, 7300, 7402, 7602, 7700, 7702, 7703, 7806, 7808, 7811). None of the four tools named
  above as weak is among them.

### Study results (protocol v13)

Trainings: jobs 12497621 ("varied, memory") and 12497626 ("varied, no memory") on full
B200s on 8-9 December at `98ab6c3`, seeds 1-3, 1,000 iterations, 16,384 worlds (about 2.8
and 2.5 GPU-hours). Evaluations: jobs 33a and 33b on 1/7 MIG slices on 9 December at
`36ea944`, final checkpoints, all 48 test tools, scenario seed 2002, 128 episodes per path
type, normally and under v11's nine object probes (about 0.45 GPU-hours each). The
analysis ran in job 33b (`outputs/analysis_v13/objects.txt`). The baseline ("one disk") is
v10's best policy, with its existing evaluations.

**Success per condition** (%, both path types, mean ± sd over seeds)

| Condition | Tools | Varied, memory | Varied, no memory | One disk |
| --- | --- | --- | --- | --- |
| standard disk | 48 | 87.7 ± 1.4 | 89.9 ± 1.9 | 89.4 ± 1.7 |
| six size and physics probes | 44 | 81.1 ± 1.0 | 83.5 ± 2.8 | 82.4 ± 1.9 |
| three new shapes | 46 | 82.3 ± 1.5 | 84.3 ± 3.7 | 85.7 ± 1.6 |
| `disk_small` | 48 | 65.5 ± 1.8 | 68.1 ± 3.5 | 63.3 ± 2.8 |
| `disk_large` | 44 | 89.6 ± 1.2 | 91.2 ± 2.6 | 90.8 ± 2.2 |
| `light` | 48 | 84.3 ± 1.2 | 86.2 ± 2.2 | 85.1 ± 0.9 |
| `heavy` | 48 | 91.4 ± 0.7 | 92.3 ± 2.7 | 93.4 ± 1.1 |
| `slippery` | 48 | 75.8 ± 2.0 | 81.2 ± 3.3 | 78.7 ± 2.7 |
| `grippy` | 48 | 80.1 ± 1.3 | 82.1 ± 4.0 | 82.9 ± 2.3 |
| `square` | 48 | 81.5 ± 1.5 | 84.2 ± 3.4 | 85.5 ± 1.0 |
| `rectangle` | 46 | 79.4 ± 2.0 | 81.2 ± 5.1 | 83.9 ± 2.3 |
| `hexagon` | 47 | 85.9 ± 0.9 | 87.6 ± 2.7 | 87.7 ± 1.6 |

Fewer than 48 tools: a probe's object would touch these tools at the start, so they are
skipped (v11). Every comparison uses the tools common to all three arms.

**The two contrasts** (points, 95 % bootstrap over each arm's seeds)

| Condition | Varied, memory minus one disk | Memory with varied disks (change from the standard disk, memory minus no memory) |
| --- | --- | --- |
| standard disk | −1.7 [−3.8, +0.3] | |
| six size and physics probes | −1.3 [−3.1, +0.6] | −0.3 [−1.2, +0.5] |
| three new shapes | **−3.5 [−5.5, −1.5]** | −0.2 [−2.1, +1.4] |
| `disk_small` | +2.2 [−1.0, +5.2] | −0.4 [−2.3, +1.6] |
| `disk_large` | −1.3 [−3.5, +1.1] | −0.2 [−1.1, +0.6] |
| `light` | −0.9 [−2.2, +0.6] | +0.3 [−0.3, +1.0] |
| `heavy` | **−2.0 [−3.1, −0.8]** | +1.3 [−0.8, +3.5] |
| `slippery` | −2.9 [−5.9, +0.2] | **−3.2 [−5.3, −1.1]** |
| `grippy` | **−2.8 [−5.4, −0.5]** | +0.2 [−2.6, +2.9] |
| `square` | **−4.1 [−5.8, −2.4]** | −0.5 [−2.3, +0.8] |
| `rectangle` | **−4.6 [−7.2, −1.9]** | −0.2 [−3.5, +2.6] |
| `hexagon` | **−1.7 [−3.4, −0.1]** | +0.3 [−0.8, +1.2] |

Bold: the interval excludes zero.

- **All four fixed read-outs are no.** Varied training does not help on the six size and
  physics probes, it does not carry over to the new shapes, it has no established cost on
  the standard disk, and memory does not help with an unannounced object.
- **Varied disks did not make the memory policy more robust; if anything, less.** It is
  2-5 points below the one-disk policy on the new shapes and on `heavy`, `grippy`,
  `square`, `rectangle` and `hexagon`. The only probe where it is ahead is the small disk,
  v11's largest weakness (+2.2), and that interval includes zero. The small disk still
  costs about 22 points against the standard disk.
- **Memory is still worth nothing with an unknown object.** With memory, the change from
  the standard disk to the probes is the same as without it, and on the slippery disk
  memory loses 3.2 points more.
- **The policy without memory scores highest in most point estimates**, but its seeds
  spread two to three times as much, and v13 has no one-disk policy without memory to
  compare it with (see the protocol's limits).
- **Limits.** Three seeds per arm detect only large differences. Protocol v15 repeats
  these comparisons with five seeds and adds the missing arm; where both ask the same
  question, v15's answer counts.

### Study results (protocol v14)

Job 28a on a 1/7 MIG slice on 8 December at `98ab6c3`: v10's best policy (critic +
curriculum), seeds 1-3, on the six new kinds of path with all 48 test tools, scenario seed
2002, 128 episodes per kind (144 evaluations, about 0.13 GPU-hours). The analysis ran in the
same job (`outputs/analysis_v14/new_paths.txt`). Nothing was trained.

| Kind | Success (%) | Compared with | Change (points) | Off the path | Not finished | No stable finish |
| --- | --- | --- | --- | --- | --- | --- |
| straight (protocol) | 89.3 ± 1.5 | | | 9 | 2 | 0 |
| curve (protocol) | 89.5 ± 1.9 | | | 8 | 2 | 1 |
| `turned_45` | 55.6 ± 6.0 | straight | **−33.7 [−41.4, −26.5]** | 24 | 19 | 2 |
| `turned_90` | 0.1 ± 0.0 | straight | **−89.2 [−93.1, −83.8]** | 16 | 84 | 0 |
| `long_straight` | 84.1 ± 2.0 | straight | −5.2 [−7.0, −3.7] | 12 | 3 | 1 |
| `long_curve` | 78.4 ± 3.4 | curve | **−11.1 [−14.0, −8.1]** | 18 | 3 | 1 |
| `sharp_curve` | 79.9 ± 1.6 | curve | −9.6 [−12.9, −6.5] | 15 | 2 | 3 |
| `s_curve` | 85.0 ± 3.3 | `long_curve` | +6.6 [+2.8, +10.4] | 11 | 3 | 1 |

Success is the mean ± sd over seeds, the change has a 95 % bootstrap over seeds and tools,
and the failures are shares of all episodes (%). Bold: a weakness by the fixed read-out.

- **Three kinds are weaknesses: `turned_45`, `turned_90` and `long_curve`.** By the rule
  fixed in advance, training on varied paths is therefore proposed as a new version.
- **Direction is the large gap.** The policy almost never completes a path that goes 90
  degrees to the side, and at 45 degrees it loses 34 points. At 90 degrees, 84 % of the
  episodes end without reaching every checkpoint and without leaving the path. Such a path
  needs the tool at the side of the disk, which no training path asked for. Whether the
  approach or the push fails was not analysed.
- **Length and bends cost much less.** Longer and sharper paths lose 5-11 points, mostly by
  leaving the path. `sharp_curve` stays just under the 10-point rule, so it does not count as a
  weakness, but its loss is clear.
- **Two opposite bends are not an extra difficulty.** The S-curve is 6.6 points easier than
  the long curve. Its bends are also shallower (3-3.5 against 3.5-4.5 cm), so this is no
  clean test of the change of direction.
- **Limits.** One policy recipe with three seeds, and no paths towards the robot.

### Study results (protocol v15)

Trainings: jobs 12497683 ("one disk, no memory", seeds 1-3, about 2.4 GPU-hours) and
12497689 (seeds 4 and 5 of "varied, memory" and of "one disk", about 3.7 GPU-hours) on full
B200s on 9 December at `98ab6c3`, 1,000 iterations, 16,384 worlds. Evaluations: jobs 34a and
34b on 1/7 MIG slices on 9 December at `36ea944`, set up like v13's. The analysis in job 34b
stopped because a training tool in the summary lacked seeds 4 and 5; the script now checks
only the test tools it uses (`0577f52`), and the analysis ran again in job 37a
(`outputs/analysis_v15/objects_fixed.txt`). The read-outs and their rules are unchanged.
"Varied, no memory" is v13's arm, seeds 1-3.

**Success per condition** (%, both path types, mean ± sd over seeds)

| Condition | Tools | Varied, memory (5 seeds) | Varied, no memory (3) | One disk (5) | One disk, no memory (3) |
| --- | --- | --- | --- | --- | --- |
| standard disk | 48 | 87.9 ± 1.3 | 89.9 ± 1.9 | 89.0 ± 1.6 | 84.8 ± 2.4 |
| six size and physics probes | 44 | 81.1 ± 1.2 | 83.5 ± 2.8 | 81.7 ± 2.0 | 78.7 ± 3.8 |
| three new shapes | 46 | 82.6 ± 1.1 | 84.3 ± 3.7 | 85.2 ± 1.4 | 80.4 ± 3.4 |
| `disk_small` | 48 | 64.7 ± 2.1 | 68.1 ± 3.5 | 62.4 ± 3.2 | 61.4 ± 4.5 |
| `disk_large` | 44 | 89.7 ± 1.2 | 91.2 ± 2.6 | 90.3 ± 1.8 | 85.4 ± 4.4 |
| `light` | 48 | 84.1 ± 1.0 | 86.2 ± 2.2 | 84.8 ± 1.2 | 81.4 ± 3.1 |
| `heavy` | 48 | 91.8 ± 1.2 | 92.3 ± 2.7 | 93.1 ± 0.9 | 88.3 ± 2.5 |
| `slippery` | 48 | 75.8 ± 3.2 | 81.2 ± 3.3 | 77.4 ± 3.3 | 75.7 ± 5.6 |
| `grippy` | 48 | 80.3 ± 1.1 | 82.1 ± 4.0 | 82.5 ± 2.6 | 80.0 ± 3.9 |
| `square` | 48 | 82.1 ± 1.4 | 84.2 ± 3.4 | 85.0 ± 1.2 | 80.5 ± 3.3 |
| `rectangle` | 46 | 79.4 ± 1.5 | 81.2 ± 5.1 | 83.7 ± 1.7 | 77.6 ± 4.7 |
| `hexagon` | 47 | 86.2 ± 1.0 | 87.6 ± 2.7 | 87.1 ± 1.5 | 83.0 ± 2.3 |

**Varied training, with and without memory** (success, points, 95 % bootstrap over each
arm's seeds)

| Condition | Varied, memory minus one disk | Varied, no memory minus one disk, no memory |
| --- | --- | --- |
| standard disk | −1.1 [−2.6, +0.6] | **+5.1 [+2.5, +7.8]** |
| six size and physics probes | −0.7 [−2.5, +1.2] | **+4.8 [+0.7, +9.2]** |
| three new shapes | **−2.7 [−4.1, −1.3]** | +3.9 [−0.4, +8.3] |
| `disk_small` | +2.3 [−0.8, +5.3] | **+6.7 [+1.5, +11.9]** |
| `disk_large` | −0.6 [−2.3, +1.1] | **+5.8 [+1.5, +10.7]** |
| `light` | −0.7 [−1.9, +0.6] | **+4.7 [+1.3, +8.3]** |
| `heavy` | **−1.3 [−2.5, −0.1]** | **+4.0 [+0.6, +7.4]** |
| `slippery` | −1.5 [−5.1, +2.1] | +5.5 [−0.4, +11.5] |
| `grippy` | **−2.1 [−4.4, −0.0]** | +2.2 [−2.7, +7.0] |
| `square` | **−2.8 [−4.4, −1.4]** | +3.7 [−0.5, +7.9] |
| `rectangle` | **−4.3 [−6.0, −2.4]** | +3.6 [−2.5, +9.6] |
| `hexagon` | −0.9 [−2.4, +0.5] | **+4.6 [+1.5, +7.7]** |

**What memory is worth** (change from the standard disk to each probe, memory minus no
memory, points, 95 % bootstrap)

| Condition | After varied disks | After one disk | Difference (what varied training adds to memory) |
| --- | --- | --- | --- |
| six size and physics probes | −0.6 [−1.5, +0.2] | −1.2 [−2.6, +0.4] | +0.6 [−1.1, +2.3] |
| three new shapes | +0.0 [−1.9, +1.6] | +0.7 [−0.4, +1.8] | −0.7 [−2.9, +1.4] |
| `disk_small` | −1.4 [−3.4, +0.8] | **−3.2 [−5.8, −0.6]** | +1.7 [−1.5, +5.1] |
| `disk_large` | −0.1 [−0.7, +0.6] | +0.4 [−1.6, +2.3] | −0.5 [−2.4, +1.5] |
| `light` | −0.1 [−0.9, +0.7] | −0.8 [−1.8, +0.1] | +0.7 [−0.5, +2.0] |
| `heavy` | +1.4 [−0.4, +3.5] | +0.6 [−0.3, +1.5] | +0.8 [−1.3, +3.1] |
| `slippery` | **−3.5 [−5.8, −1.0]** | −2.5 [−6.4, +0.8] | −0.9 [−5.1, +3.5] |
| `grippy` | +0.2 [−2.4, +2.8] | −1.7 [−3.6, +0.3] | +1.8 [−1.4, +5.0] |
| `square` | −0.1 [−1.8, +1.4] | +0.3 [−1.1, +1.4] | −0.3 [−2.5, +1.8] |
| `rectangle` | −0.2 [−3.4, +2.6] | **+1.9 [+0.1, +4.3]** | −2.2 [−6.0, +1.5] |
| `hexagon` | +0.4 [−0.6, +1.2] | −0.1 [−0.6, +0.4] | +0.5 [−0.6, +1.5] |

Bold: the interval excludes zero.

- **Fixed read-outs.** With memory, varied training does not help on the six size and
  physics probes, does not carry over to the new shapes and has no established cost on the
  standard disk; memory does not help with an unannounced object. Without memory, varied
  training helps (yes). It does not make memory worth more (no). These answers replace
  v13's, which agreed on the four shared questions.
- **Varied disks help only the policy without memory.** Without memory they add 4-7 points
  on the standard disk and on most probes. With memory they add nothing, and on the new
  shapes, `square` and `rectangle` they cost 3-4 points.
- **Memory and varied disks seem to do the same job.** Each one alone lifts the policy
  without memory to about the same level (87.9-89.9 % on the standard disk, 81-84 % on the
  probes); together they give no more. Memory's value with an unusual object stays near zero
  whichever disk the policy was trained on.
- **The best policy is unchanged.** "One disk" (v10's best policy) is within 1-3 points of
  every other arm and the most consistent across seeds; "varied, no memory" has the highest
  means but spreads two to three times as much.
- **Limits.** The two arms without memory have three seeds, so their intervals are wide. The
  small disk stays about 22-27 points below the standard disk for every arm.

### Study results (protocol v16, paths)

Trainings: plans 32a ("varied paths") and 32b ("varied disks and paths") on full B200s on
9 December at `36ea944`, after a pilot (31a, `98ab6c3`). Seeds 1-3, 1,000 iterations, 16,384
worlds, about 2.8 GPU-hours each. Evaluations: jobs 36a and 36b on 1/7 MIG slices on
9 December at `36ea944`, final checkpoints, all 48 test tools, scenario seed 2002, 128
episodes per kind, on the protocol paths and v14's six kinds (about 0.18 GPU-hours each).
The analysis ran in job 36b (`outputs/analysis_v16_paths/paths.txt`). "One path family" is
v10's best policy, with v14's evaluations. The object probes of "varied disks and paths" are
reported separately.

**Success per kind** (%, 48 tools, mean ± sd over seeds)

| Kind | Varied paths | Varied disks and paths | One path family |
| --- | --- | --- | --- |
| straight (protocol) | 84.8 ± 2.5 | 65.4 ± 4.3 | 89.3 ± 1.5 |
| curve (protocol) | 87.3 ± 1.4 | 68.0 ± 3.5 | 89.5 ± 1.9 |
| `turned_45` | 92.3 ± 1.7 | 71.7 ± 3.4 | 55.6 ± 6.0 |
| `turned_90` | 66.5 ± 14.7 | 41.9 ± 9.7 | 0.1 ± 0.0 |
| `long_straight` | 79.6 ± 2.2 | 61.9 ± 2.2 | 84.1 ± 2.0 |
| `long_curve` | 80.3 ± 1.9 | 63.7 ± 1.6 | 78.4 ± 3.4 |
| `sharp_curve` | 88.1 ± 2.2 | 67.4 ± 2.8 | 79.9 ± 1.6 |
| `s_curve` (unseen) | 84.4 ± 0.8 | 65.1 ± 2.9 | 85.0 ± 3.3 |
| protocol paths | 86.0 ± 1.9 | 66.7 ± 3.9 | 89.4 ± 1.7 |
| five trained kinds | 81.4 ± 3.2 | 61.3 ± 2.0 | 59.6 ± 1.9 |

**Differences** (points, 95 % bootstrap over seeds and tools)

| Kind | Varied paths minus one path family | Varied disks and paths minus one path family | Varied disks and paths minus varied paths |
| --- | --- | --- | --- |
| straight | **−4.5 [−8.9, −0.7]** | **−23.9 [−33.8, −14.6]** | **−19.4 [−29.3, −10.0]** |
| curve | −2.2 [−5.9, +1.0] | **−21.5 [−30.6, −13.1]** | **−19.3 [−28.2, −11.2]** |
| `turned_45` | **+36.7 [+29.2, +44.7]** | **+16.1 [+5.5, +26.0]** | **−20.6 [−29.7, −12.3]** |
| `turned_90` | **+66.5 [+51.0, +78.8]** | **+41.8 [+30.7, +53.7]** | **−24.6 [−40.9, −6.3]** |
| `long_straight` | **−4.6 [−9.2, −0.5]** | **−22.2 [−31.7, −13.6]** | **−17.6 [−26.6, −9.3]** |
| `long_curve` | +1.9 [−3.4, +6.1] | **−14.7 [−24.2, −6.1]** | **−16.6 [−25.1, −8.8]** |
| `sharp_curve` | **+8.2 [+4.0, +12.6]** | **−12.5 [−22.3, −3.4]** | **−20.8 [−30.1, −12.1]** |
| `s_curve` | −0.6 [−4.8, +3.7] | **−19.9 [−29.4, −11.2]** | **−19.2 [−28.2, −11.1]** |
| protocol paths | **−3.4 [−7.2, −0.3]** | **−22.7 [−32.3, −13.9]** | **−19.3 [−28.6, −10.7]** |
| five trained kinds | **+21.7 [+17.0, +25.7]** | +1.7 [−6.8, +9.3] | **−20.1 [−28.4, −12.1]** |

Bold: the interval excludes zero.

- **Varied paths fix direction.** On the five trained kinds they gain **21.7** points
  (read-out: helps, yes). A path turned by 90 degrees goes from 0.1 to 66.5 % and one turned
  by 45 degrees from 55.6 to 92.3 %; `sharp_curve` gains 8 points.
- **They cost a little on the protocol paths** (−3.4 points; read-out: a cost, yes), most on
  the straight and long straight paths (about −4.5 each).
- **They do not carry over to S-curves** (−0.6 points; read-out: no). The baseline was
  already at 85 % there, so there was little to gain.
- **`turned_90` is still a weakness by v14's rule** for both policies (−18.2 points from
  straight with varied paths, −23.5 with varied disks and paths), and its seeds spread
  widely (± 14.7). The other kinds are no longer weaknesses.
- **Adding varied disks costs about 20 points on every kind** (read-out: a cost, yes),
  including the protocol paths. This looks like slower learning rather than a limit
  specific to some kind. In training (`plot_training_curves.py`, `path_success`, contact
  starts included), "varied disks and paths" reached 0.14 at iterations 400-499, against 0.42
  for "varied paths" and 0.54 for v13's "varied, memory". It ended at 0.68 against 0.83, and
  gained 8.8 points over the last 200 iterations, more than either (5.6 and 1.9); two of
  three seeds were still rising. Longer training would be a new protocol version.
- **Limits.** Three seeds, 1,000 iterations, and evaluation directions fixed at 45 and 90
  degrees, not the full training range.

### Study results (protocol v16, objects)

Job 36c on a 1/7 MIG slice on 9 December at `36ea944`: "varied disks and paths", seeds 1-3,
final checkpoints, all 48 test tools, the protocol paths, scenario seed 2002, 128 episodes per
path type, under v11's nine object probes (1,275 evaluations; tools whose start would touch a
larger object are skipped, as in v11; about 0.4 GPU-hours). Its normal evaluations come from
job 36b. "Varied, memory" and "one disk" are v13's arms, seeds 1-3, with their existing
evaluations. The analysis ran in job 36c (`outputs/analysis_v16_objects/objects.txt`).

**Success per condition** (%, both path types, mean ± sd over seeds)

| Condition | Tools | Varied disks and paths | Varied, memory | One disk |
| --- | --- | --- | --- | --- |
| standard disk | 48 | 66.7 ± 3.9 | 87.7 ± 1.4 | 89.4 ± 1.7 |
| six size and physics probes | 44 | 63.0 ± 3.1 | 81.1 ± 1.0 | 82.4 ± 1.9 |
| three new shapes | 46 | 65.5 ± 3.0 | 82.3 ± 1.5 | 85.7 ± 1.6 |
| `disk_small` | 48 | 52.3 ± 1.9 | 65.5 ± 1.8 | 63.3 ± 2.8 |
| `disk_large` | 44 | 70.6 ± 3.8 | 89.6 ± 1.2 | 90.8 ± 2.2 |
| `light` | 48 | 64.3 ± 3.0 | 84.3 ± 1.2 | 85.1 ± 0.9 |
| `heavy` | 48 | 70.0 ± 4.2 | 91.4 ± 0.7 | 93.4 ± 1.1 |
| `slippery` | 48 | 56.2 ± 3.0 | 75.8 ± 2.0 | 78.7 ± 2.7 |
| `grippy` | 48 | 64.6 ± 3.4 | 80.1 ± 1.3 | 82.9 ± 2.3 |
| `square` | 48 | 65.9 ± 3.3 | 81.5 ± 1.5 | 85.5 ± 1.0 |
| `rectangle` | 46 | 64.1 ± 2.3 | 79.4 ± 2.0 | 83.9 ± 2.3 |
| `hexagon` | 47 | 66.7 ± 3.6 | 85.9 ± 0.9 | 87.7 ± 1.6 |

**Differences** (points, 95 % bootstrap over each arm's seeds)

| Condition | Varied disks and paths minus one disk | Varied disks and paths minus varied, memory |
| --- | --- | --- |
| standard disk | **−22.7 [−26.2, −18.6]** | **−21.0 [−24.3, −17.1]** |
| six size and physics probes | **−19.4 [−22.6, −16.1]** | **−18.1 [−20.7, −15.2]** |
| three new shapes | **−20.2 [−23.1, −16.8]** | **−16.7 [−19.6, −13.5]** |
| `disk_small` | **−11.0 [−14.2, −8.0]** | **−13.2 [−15.7, −10.7]** |
| `disk_large` | **−20.2 [−24.1, −15.8]** | **−18.9 [−22.1, −15.0]** |
| `light` | **−20.8 [−23.2, −17.8]** | **−20.0 [−22.6, −17.2]** |
| `heavy` | **−23.4 [−26.5, −19.2]** | **−21.4 [−24.2, −17.0]** |
| `slippery` | **−22.5 [−26.2, −18.8]** | **−19.6 [−22.9, −16.3]** |
| `grippy` | **−18.3 [−21.9, −14.6]** | **−15.5 [−18.6, −12.1]** |
| `square` | **−19.7 [−22.4, −16.3]** | **−15.6 [−18.5, −12.0]** |
| `rectangle` | **−19.8 [−22.5, −17.1]** | **−15.3 [−17.9, −12.6]** |
| `hexagon` | **−21.0 [−24.3, −17.4]** | **−19.2 [−22.1, −15.4]** |

Bold: the interval excludes zero.

- **Both fixed read-outs go against the combined policy.** It does not help on the six size
  and physics probes (−19.4 points against one disk; read-out: helps, no), and adding varied
  paths costs there (−18.1 against varied disks alone; read-out: a cost, yes).
- **The loss is the same on every object as on the standard disk.** The combined policy is
  11-23 points below one disk everywhere, and 21-23 on the standard disk itself. Training on
  both did not make it more robust to the object; it is weaker overall.
- **The gap is smallest on the small disk** (−11.0 against one disk), the probe where every
  policy is weak. Its drop from the standard disk (14 points) is smaller than the one-disk
  policy's (26), but from a much lower level.
- **This matches the paths study.** The combined policy lost about 20 points on every kind of
  path as well, and its training success was still rising at 1,000 iterations. Whether longer
  training would close the gap was not tested; it would be a new protocol version.
- **Limits.** Three seeds per arm. The baselines were evaluated in earlier jobs on the same
  scenario file, so GPU contact simulation adds a little noise between jobs.

### Object contact diagnostics

Set `OBJECT_DIAGNOSTICS=1` for `deploy/ucloud/run.sh evaluate` to record
tool-object contact and object orientation in each path trace. Run the same
checkpoint, tool and frozen scenarios with and without an object probe, then
compare the matching evaluation folders:

```bash
python scripts/analyze_object_failures.py --baseline 'BASELINE_GLOB' --probe 'OBJECT_PROBE_GLOB' --out outputs/object_diagnostics.json
```

The summaries are descriptive. Contact duration is measured in policy-step
units and previous evaluation traces must be rerun to record contacts. Only
steps up to the first latched success are counted; failures use the full horizon.
The sensor samples force across substeps and the final contact flag. Very weak
or cancelling contact forces can be missed, so this is a simulator diagnostic,
not a tactile signal available to the policy.

To run the frozen v10 protocol on UCloud with its 48 test tools and each of the
provided PointNet+LSTM checkpoints (no training), first ensure the frozen scenario
file and checkpoints exist, then run:

```bash
bash deploy/ucloud/object_diagnostics.sh outputs/object_diagnostics_v17 \
  outputs/scenarios/path_eval_seed2002_n128.json CHECKPOINT_SEED1 CHECKPOINT_SEED2 CHECKPOINT_SEED3
```

The output folder must be new. Each object is compared with the normal disk on
the same tools, scenarios and checkpoints. Larger shapes can be invalid at a
tool's initial pose: those pairs are excluded and listed in the JSON. The output
contains per-tool, per-path and per-checkpoint descriptive measures. For a quick
pilot use `EVAL_TOOLS="200 201"` before running the complete set.

### Running on UCloud

`deploy/ucloud` sets up and runs the baseline on a UCloud GPU job. All results
above come from a B200 MIG slice (1g.23gb: one seventh of the GPU, 20 GiB) with
4096 environments: about 0.62 s per PPO iteration, so about 10.5 minutes per
1000-iteration seed and under 2 hours for 10 seeds; evaluating 10 checkpoints
on 256 paths takes about 20 minutes. Put the repository in a UCloud drive
folder, either by uploading it or with `git clone` in a Terminal job, and mount
that folder under `/work` when starting the job. The Python environment, uv
cache and MuJoCo Menagerie are installed beside the repository, so they persist
between jobs; `outputs/` stays inside the repository.

```bash
bash deploy/ucloud/setup.sh                 # every new job; reuses the Python environment
bash deploy/ucloud/run.sh check             # GPU check, pytest, scripted point and path pushes
bash deploy/ucloud/run.sh smoke             # 50-iteration PPO run
SEEDS="1 2 3" bash deploy/ucloud/run.sh train
bash deploy/ucloud/run.sh evaluate outputs/runs/panda_pushing/RUN*/model_999.pt
bash deploy/ucloud/run.sh summarize        # success mean +/- sd over seeds per setting
```

`setup.sh` installs PyTorch from the CUDA 12.8 wheel index, which Blackwell GPUs
require, and `gpu_check.py` stops early if PyTorch or Warp cannot run kernels on
the GPU. The simulation and training stack is pinned to the versions of the
protocol v2 study (`deploy/ucloud/constraints.txt`: torch 2.15.0, warp-lang
1.19.0, mujoco and mujoco-warp 3.11.0, mjlab 1.6.0, numpy 2.5.5, mjviser 0.0.16),
so a later job does not pick up newer releases. mjviser 0.0.17, mjlab's viewer,
pulls in `mujoco-core` 4.0.1 next to mujoco 3.11.0; `setup.sh` removes it from
older environments, and `gpu_check.py` stops if it is present or if the MuJoCo
library that loads differs from the installed package. The protocol v2 study ran
in an environment that still held `mujoco-core` 4.0.1, so which native MuJoCo
library compiled its models is unknown (the physics ran in MuJoCo Warp 3.11.0
either way). Re-evaluating one study checkpoint (geometry, seed 8, tools 203 and
206, the same 256 paths per tool) in the cleaned environment gave 28.1 / 21.9 %
and 0.0 / 14.8 % success (straight / curve), against 23.4 / 21.1 % and
0.0 / 14.1 % in the study: within the episode-to-episode variation of GPU
contact (about 5 points for 128 paths), so there is no sign that it changed the
results. `run.sh` takes its settings from environment variables (`NUM_ENVS`,
default 4096; `ITERATIONS`; `SEEDS`; `ENTROPY_COEF`; `PATH_REWARD`;
`CONTACT_STARTS`, the share of contact-start episodes, recorded with `run.sh starts`
or automatically before training;
`CLIP_ACTIONS` and `PROBE` (a diagnostic probe, protocol v4) for evaluation;
`EVAL_SEED`, default 1001; `EVAL_COUNT`, paths per type, default 32; `NEW_PATHS=1`,
protocol v14's kinds of path instead, `evaluate` only) and writes a
log of each stage to `outputs/ucloud_logs`. For an unattended job, write the
commands, one per line, to a plan file `plan.txt` next to the repository on
`/work` and select `deploy/ucloud/batch.sh` as the batch script: it runs
`pipeline.sh`, which sets up, runs the plan in order, stops at the first failure,
writes `outputs/ucloud_logs/pipeline_latest.status` (`DONE` or `FAILED <step>`)
and ends the job, so no GPU idles after a failure. Without a plan, `batch.sh` runs
the single `STAGE` (and `CHECKPOINT`, space-separated, for `evaluate`) set at its
top. Batch jobs stop at their time limit; continue an interrupted run with
`--resume`. One evaluation (128 worlds) leaves most of a B200 idle, so a plan line
can run several evaluate stages at once with `deploy/ucloud/parallel.sh 'COMMAND'
'COMMAND' ...`, which fails if any of them fails.

**Story figures and videos.** `scripts/plot_story.py` draws the overview figures in
`docs/figures/story` from this README's published numbers. `deploy/ucloud/story_videos.sh`
renders rollout videos (MP4 and GIF) of the main steps and limits. Their tools, path and
training seed were fixed before any video was seen, and each panel states the episode's
outcome and, where evaluated, the checkpoint's measured success on that tool.

## Working together

- `main` holds reviewed, reproducible milestones; `dev` is the integration branch.
- Create a short-lived branch from `dev`, e.g. `feature/pushing-env` or `experiment/geometry-encoder`.
- Open a pull request into `dev`; include what changed, how to reproduce it and relevant checks. Another member reviews before merging.
- Keep experiment settings, seeds, code revision and results together outside Git; do not commit checkpoints, datasets or generated assets.
- Run `python -m pytest` before requesting a review. Agree on experiment splits and metrics before comparing results.
- Run `ruff check src tests scripts` and `ruff format --check src tests scripts` before requesting a review.

For the first experiment, agree on a common observation frame for robot state,
object state, goal and tool points. Keep the generated `design.json` and
train/test manifests with experiment artifacts. Check that the selected tool
poses are reachable and that the test set contains no training designs.

## Layout

- `src/effector_geometry/`: tool generation and validation, the simulated scene and task, the policies, and the evaluation protocol (`protocol.py`).
- `scripts/`: training, evaluation, analysis, figures and rollout videos.
- `deploy/ucloud/`: running the jobs on UCloud.
- `tests/`: regression tests.
- `docs/figures/`: figures used in this README.
- `lecture/`: the interactive lecture (one HTML file) and its sources.
- `outputs/`: local generated assets and results, not tracked.
