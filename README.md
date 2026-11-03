# Geometry-Aware Pushing

Can one robot policy push an object with end-effectors whose shapes it has not seen during training?

This repository currently contains the procedural geometry generator and its tests. The Panda pushing environment and policy training are **not implemented yet**. Generated assets can be used to develop those components.

## Setup

Use Python 3.11 or later in a fresh environment:

```bash
conda create -n geometry-pushing python=3.11 -y
conda activate geometry-pushing
python -m pip install -e '.[dev]'
python -m pytest
```

This setup installs CPU MuJoCo and the geometry tools. GPU-parallel mjlab training requires a separate compatible Linux/NVIDIA setup; it is not configured or validated here yet. On Windows, use WSL for that part.

MuJoCo and trimesh are pinned to the versions verified with the geometry tests.
The current test suite detected a connectivity discrepancy with MuJoCo 3.17 and
trimesh 5.2; compatibility with either update needs investigation before changing
the pins. Other dependencies are not locked, so this is not a fully reproducible
research environment yet.

## Generate and inspect tools

```bash
geometry-pushing sample --seed 100 --count 12 --points 1024 --out outputs/example
geometry-pushing gallery outputs/example
geometry-pushing view --design outputs/example/seed_000100/design.json
```

The gallery uses MuJoCo rendering; headless Linux requires EGL support. The viewer requires a graphical display. The generator refuses to overwrite an existing asset bank. Generated files are ignored by Git.

Each tool includes `design.json`, `tool.xml`, `scene.xml`, `surface.npz` and `validation.json`. The point cloud is expressed in the mounting frame, in metres; local +Z points away from the flange. `tool.xml` contains a single rigid body with compound collision geometry. Seeds are reproducible for a given code version and configuration; save the generated designs and commit hash for experiments.

`surface.npz` contains `points`, `normals`, and `part_ids`. The IDs index the
ordered design parts excluding the mount, not MuJoCo geometry IDs. Surfaces are
tessellated approximations. Generation rejects disconnected components and can
resample; this requires compiling a MuJoCo model and has not been benchmarked
for large asset banks. Changes to the generator may change designs for a seed.

The generator samples independently parameterized supports and contact shapes.
Designs made with the older `legacy` or `coherent` generators are not supported.

## Scope and next steps

Start with a Panda, one disk, one fixed low-level controller and pushing toward a goal. Integrate generated tools, establish a single-tool RL baseline, then train across multiple tools. Evaluate held-out geometries and compare against a policy without geometry input. Choose train/test splits before training; a new random seed alone does not establish out-of-distribution generalization.

Geometry validation checks compilation and structural properties, not reachability, pushing feasibility or learning. Compound collision pieces can overlap at joints, so computed mass and inertia are approximate. Varying tool assets across parallel mjlab environments remains to be implemented and benchmarked.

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

`python scripts/check_reachability.py --panda-xml /path/to/panda_nohand.xml`
tries a handful of sampled tool surface points at one disk contact target using
static inverse kinematics, then reports the best position error and unwanted
penetrations. It does not validate collision-free motion, stable contact, or an
actual push; failure to find a candidate is not proof of unreachability. This is
an exploratory diagnostic, not a feasibility filter.

Saved designs from earlier versions of the composed generator can be loaded,
but their configuration is migrated and the resulting digest may differ. Keep
the original files and manifest when reproducing an older asset bank.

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

- `src/effector_geometry/`: geometry generation, export, inspection and validation.
- `tests/`: existing geometry regression tests.
- `outputs/`: local generated assets, not tracked.

The immediate research task is environment integration, not an already trained policy. Add new components when their interfaces and implementation are ready.
