#!/usr/bin/env bash
# Run one stage of the path-tracking baseline on UCloud.
#
#   bash deploy/ucloud/run.sh check            # tests, scenarios and scripted path check
#   bash deploy/ucloud/run.sh sweep            # compare scripted controller settings
#   bash deploy/ucloud/run.sh starts           # record contact starts with the scripted controller
#   bash deploy/ucloud/run.sh smoke            # short PPO run to check the reward terms
#   bash deploy/ucloud/run.sh train            # one PPO run per seed in SEEDS
#   bash deploy/ucloud/run.sh evaluate CKPT... # evaluate checkpoints on the frozen scenarios
#   bash deploy/ucloud/run.sh summarize        # mean and spread over seeds per training setting
#   bash deploy/ucloud/run.sh contacts         # native MuJoCo vs Warp pushes, per generated tool
#   bash deploy/ucloud/run.sh benchmark        # throughput and GPU memory, to size multi-tool runs
#   bash deploy/ucloud/run.sh render ARGS...   # side-by-side rollout videos of checkpoints
#
# Settings come from environment variables (defaults below). Outputs go to the
# repository's outputs/ folder, which is on the persistent /work mount, and every
# stage also writes a log under outputs/ucloud_logs.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${WORK_DIR:-$(dirname "$REPO")}"
VENV="${VENV_DIR:-$WORK/venv-pushing}"
PANDA_XML="${PANDA_XML:-${MENAGERIE_DIR:-$WORK/mujoco_menagerie}/franka_emika_panda/panda_nohand.xml}"
TASK="${TASK:-path}"
NUM_ENVS="${NUM_ENVS:-4096}"
ITERATIONS="${ITERATIONS:-1000}"
SMOKE_ITERATIONS="${SMOKE_ITERATIONS:-50}"
# PPO entropy bonus; empty keeps the runner default (0.005).
ENTROPY_COEF="${ENTROPY_COEF:-}"
# Path reward for smoke/train: base, limit (terms aimed at the 2.5 cm rule), or
# limit3 (limit with a 5 mm margin, plus end-point and pushing-pose shaping), or
# limit4 (limit plus the end-point reward, trained on bends of 0-4.5 cm).
PATH_REWARD="${PATH_REWARD:-base}"
# Share of smoke/train episodes that start with the tool just behind the disk
# (e.g. 0.5); empty starts every episode from the fixed arm pose. The starts file
# is recorded (stage "starts", or automatically before training) with STARTS_SEED.
CONTACT_STARTS="${CONTACT_STARTS:-}"
STARTS_SEED="${STARTS_SEED:-3003}"
# Starts tried per tool (protocol v5 banks: 65,536 / number of tools).
STARTS_COUNT="${STARTS_COUNT:-4096}"
# Optional tag put in front of training run names (e.g. stretch for the protocol v5
# stretched bank), so banks of the same size are told apart.
RUN_TAG="${RUN_TAG:-}"
# Protocol step 4 (smoke/train): 1 gives the critic privileged observations (run
# names get pc_), and 1 tightens each world's cross-track termination from 3.5 to
# 2.5 cm as it succeeds (limit or limit4 reward; run names get tc_).
PRIVILEGED_CRITIC="${PRIVILEGED_CRITIC:-0}"
TOLERANCE_CURRICULUM="${TOLERANCE_CURRICULUM:-0}"
# Protocol v13 (smoke/train): 1 gives each world its own disk (radius, mass, friction;
# object_variation.ObjectRanges); run names get vo_. Evaluation is unchanged.
VARY_OBJECTS="${VARY_OBJECTS:-0}"
# Protocol v16 (starts/smoke/train): 1 trains on paths in other directions, longer and with
# sharper bends (paths.VARIED_PATHS); run names get vp_. Its contact starts are recorded for
# these paths, in a folder of their own. Evaluation is unchanged.
VARY_PATHS="${VARY_PATHS:-0}"
if [ "$VARY_PATHS" = 1 ]; then starts_dir=outputs/contact_starts_varied_paths; else starts_dir=outputs/contact_starts; fi
# Action limit at evaluation time; empty keeps the training limit (1.0).
CLIP_ACTIONS="${CLIP_ACTIONS:-}"
# Diagnostic probe at evaluation time (effector_geometry/probes.py: cloud_fixed,
# cloud_noise, cloud_pose, cloud_partial and the region probes cloud_resample,
# cloud_head, cloud_support, cloud_tip, cloud_no_tip for PointNet policies;
# memory_reset and memory_window<k> for recurrent ones; start_shared and
# start_shared_in_range, with START_POSTURE, and the start offsets start_raise<k> and
# start_back<k>, for any policy; the object probes object_<name> of protocol v11, which
# push another object than the training disk, for any policy); empty evaluates normally.
# Result folders get _probe-<name>.
PROBE="${PROBE:-}"
# Recurrent policies: save the hidden state of this many episodes per path type
# (evaluate_path.py --save-hidden, for scripts/analyze_hidden_state.py); empty saves none.
SAVE_HIDDEN="${SAVE_HIDDEN:-}"
# Set to 1 to record tool-object contact and orientation during evaluation.
object_diagnostics=()
if [ "${OBJECT_DIAGNOSTICS:-0}" = 1 ]; then object_diagnostics+=(--object-diagnostics); fi
# The start_shared probes' posture (JSON from scripts/shared_start_posture.py, which
# names its probe); set it together with PROBE=start_shared or start_shared_in_range.
START_POSTURE="${START_POSTURE:-}"
SEEDS="${SEEDS:-1 2 3}"
TOOL_SEED="${TOOL_SEED:-15}"
STARTS_FILE="${STARTS_FILE:-$starts_dir/tool${TOOL_SEED}_seed${STARTS_SEED}_n${STARTS_COUNT}.pt}"
# Multi-tool training: generator seeds of the training tools (empty: one tool,
# TOOL_SEED). NUM_ENVS must be a multiple of their number. Contact starts are
# recorded per tool, with the tool's parts converted to meshes.
TRAIN_TOOLS="${TRAIN_TOOLS:-}"
# Tools a multi-tool checkpoint is evaluated on, one evaluation per tool. The
# default is the protocol's held-out set (effector_geometry/protocol.py); set it to
# "$(seq 100 115)" for the training tools (generalization gap).
EVAL_TOOLS="${EVAL_TOOLS:-200 201 202 203 204 205 206 207}"
# 1: the policy observes the tool's surface points (geometry-aware policy).
GEOMETRY_OBS="${GEOMETRY_OBS:-0}"
# 1 (with GEOMETRY_OBS=1): draw the observed points anew every episode, as the
# PointNet policies always do; run names get aug_.
POINT_AUGMENTATION="${POINT_AUGMENTATION:-0}"
# Policy network: mlp (current observation only) or lstm (recurrent: can use the
# history of its motions and the disk's reactions); run names get lstm_.
POLICY="${POLICY:-mlp}"
# Reserved for evaluation scenarios; never use it as a training seed.
EVAL_SEED="${EVAL_SEED:-1001}"
# Paths per type in the evaluation set. 32 gives about +/-8 points of sampling noise on
# a success rate near 75 %; 128 about +/-4. Keep one set per comparison.
EVAL_COUNT="${EVAL_COUNT:-32}"
# 1 (evaluate only): protocol v14's new kinds of path, made from the same evaluation set;
# scripts/analyze_new_paths.py reads the results, not the summarize stage.
NEW_PATHS="${NEW_PATHS:-0}"
if [ "$NEW_PATHS" = 1 ]; then scenario_set=new_paths; else scenario_set=path_eval; fi
if [ "$EVAL_COUNT" = 32 ]; then
    default_scenarios="outputs/scenarios/${scenario_set}_seed${EVAL_SEED}.json"
else
    default_scenarios="outputs/scenarios/${scenario_set}_seed${EVAL_SEED}_n${EVAL_COUNT}.json"
fi
SCENARIOS="${SCENARIOS:-$default_scenarios}"
# Extra check_path_push.py arguments for the gate, e.g. the best sweep settings:
# CHECK_ARGS="--lookahead 0.02 --gain 1 --speed 1 --reposition 35" (the defaults)
CHECK_ARGS="${CHECK_ARGS:-}"
# Tools for the contact check (generator seeds; default: the protocol's training and
# held-out tools, checked as multi-tool training simulates them), and extra benchmark_training.py
# arguments, e.g. BENCH_ARGS="--envs 4096 8192 --splits 1 2".
CONTACT_TOOLS="${CONTACT_TOOLS:-$(seq 100 115) $(seq 200 207)}"
BENCH_ARGS="${BENCH_ARGS:-}"
# Each setting takes several values; all combinations run in one simulation.
SWEEP_ARGS="${SWEEP_ARGS:---lookahead 0.015 0.02 0.03 --gain 0 1 2 --speed 0.5 0.7 1.0 --reposition 35 180}"

stage="${1:?usage: run.sh check|sweep|starts|smoke|train|rma TEACHER...|evaluate CHECKPOINT...|summarize|contacts|benchmark|render ARGS...}"
if [ "$NEW_PATHS" = 1 ] && [ "$stage" != evaluate ]; then
    echo "NEW_PATHS=1 applies to the evaluate stage only" >&2
    exit 2
fi
cd "$REPO"
# New containers lack the EGL loader MuJoCo imports; setup.sh installs it per job.
if ! ldconfig -p | grep -q libEGL.so.1; then
    echo "libEGL.so.1 is missing: run 'bash deploy/ucloud/setup.sh' in this job first" >&2
    exit 1
fi
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
mkdir -p outputs/ucloud_logs
stamp="$(date +%Y%m%d-%H%M%S)"
log="outputs/ucloud_logs/${stage}_${stamp}.log"
exec > >(tee -a "$log") 2>&1
echo "Stage $stage, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), log $log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

make_scenarios() {
    if [ ! -f "$SCENARIOS" ]; then
        new_paths=()
        if [ "$NEW_PATHS" = 1 ]; then new_paths=(--new-paths); fi
        python scripts/make_path_scenarios.py --seed "$EVAL_SEED" --count "$EVAL_COUNT" \
            ${new_paths[@]+"${new_paths[@]}"} --out "$SCENARIOS"
    fi
}

tool_starts_file() {
    echo "$starts_dir/tool${1}_mesh_seed${STARTS_SEED}_n${STARTS_COUNT}.pt"
}
make_starts() {
    starts_paths=()
    if [ "$VARY_PATHS" = 1 ]; then starts_paths=(--vary-paths); fi
    if [ -n "$TRAIN_TOOLS" ]; then
        # Record every missing tool in one call: many tools per simulation, one file
        # per tool (the name tool_starts_file expects).
        missing=()
        for tool in $TRAIN_TOOLS; do
            [ -f "$(tool_starts_file "$tool")" ] || missing+=("$tool")
        done
        if [ "${#missing[@]}" -gt 0 ]; then
            # 1,024 worlds per simulation and blocking launches: at 4,096 worlds the
            # recording hit CUDA error 700 unless launches blocked (v5 diagnostic job).
            CUDA_LAUNCH_BLOCKING=1 python scripts/make_contact_starts.py --panda-xml "$PANDA_XML" \
                --tool-seeds "${missing[@]}" --count "$STARTS_COUNT" --seed "$STARTS_SEED" \
                --max-worlds 1024 --out-dir "$starts_dir" ${starts_paths[@]+"${starts_paths[@]}"}
        fi
    elif [ ! -f "$STARTS_FILE" ]; then
        python scripts/make_contact_starts.py --panda-xml "$PANDA_XML" --tool-seed "$TOOL_SEED" \
            --count "$STARTS_COUNT" --seed "$STARTS_SEED" --out "$STARTS_FILE" \
            ${starts_paths[@]+"${starts_paths[@]}"}
    fi
}
# Tool and observation arguments shared by smoke and train.
tool_args=(--tool-seed "$TOOL_SEED")
if [ -n "$TRAIN_TOOLS" ]; then
    tool_args=(--tool-seeds $TRAIN_TOOLS)
fi
[ "$GEOMETRY_OBS" = 1 ] && tool_args+=(--geometry-obs)
[ "$POINT_AUGMENTATION" = 1 ] && tool_args+=(--point-augmentation)
[ -n "$RUN_TAG" ] && tool_args+=(--run-tag "$RUN_TAG")
[ "$PRIVILEGED_CRITIC" = 1 ] && tool_args+=(--privileged-critic)
[ "$TOLERANCE_CURRICULUM" = 1 ] && tool_args+=(--tolerance-curriculum)
[ "$VARY_OBJECTS" = 1 ] && tool_args+=(--vary-objects)
[ "$VARY_PATHS" = 1 ] && tool_args+=(--vary-paths)
tool_args+=(--policy "$POLICY")
start_args=()
if [ -n "$CONTACT_STARTS" ]; then
    start_args=(--contact-start-probability "$CONTACT_STARTS" --contact-starts)
    if [ -n "$TRAIN_TOOLS" ]; then
        for tool in $TRAIN_TOOLS; do start_args+=("$(tool_starts_file "$tool")"); done
    else
        start_args+=("$STARTS_FILE")
    fi
fi

case "$stage" in
    check)
        python deploy/ucloud/gpu_check.py
        PANDA_XML="$PANDA_XML" python -m pytest -q
        make_scenarios
        python scripts/check_push.py --panda-xml "$PANDA_XML"
        python scripts/check_path_push.py --panda-xml "$PANDA_XML" --scenarios "$SCENARIOS" \
            --out "outputs/path_check/$stamp" $CHECK_ARGS
        ;;
    sweep)
        make_scenarios
        python scripts/check_path_push.py --panda-xml "$PANDA_XML" --scenarios "$SCENARIOS" \
            --out "outputs/path_sweep/$stamp" $SWEEP_ARGS
        ;;
    starts)
        make_starts
        ;;
    smoke)
        [ -z "$CONTACT_STARTS" ] || make_starts
        python scripts/train_pushing.py --panda-xml "$PANDA_XML" --task "$TASK" \
            "${tool_args[@]}" --num-envs "$NUM_ENVS" --iterations "$SMOKE_ITERATIONS" \
            --seed 0 --path-reward "$PATH_REWARD" ${ENTROPY_COEF:+--entropy-coef "$ENTROPY_COEF"} \
            ${start_args[@]+"${start_args[@]}"}
        ;;
    train)
        [ -z "$CONTACT_STARTS" ] || make_starts
        for seed in $SEEDS; do
            python scripts/train_pushing.py --panda-xml "$PANDA_XML" --task "$TASK" \
                "${tool_args[@]}" --num-envs "$NUM_ENVS" --iterations "$ITERATIONS" \
                --seed "$seed" --path-reward "$PATH_REWARD" \
                ${ENTROPY_COEF:+--entropy-coef "$ENTROPY_COEF"} ${start_args[@]+"${start_args[@]}"}
        done
        ;;
    rma)
        [ $# -ge 2 ] || { echo "rma needs one or more PointNet teacher checkpoint paths" >&2; exit 2; }
        [ -z "$CONTACT_STARTS" ] || make_starts
        rma_tool_args=(--tool-seed "$TOOL_SEED")
        [ -n "$TRAIN_TOOLS" ] && rma_tool_args=(--tool-seeds $TRAIN_TOOLS)
        for teacher in "${@:2}"; do
            t_run="$(basename "$(dirname "$teacher")")"
            t_seed="${t_run##*_seed}"
            python scripts/train_rma_student.py --panda-xml "$PANDA_XML" --teacher "$teacher" \
                --policy "${RMA_POLICY:-rma}" --task "$TASK" --path-reward "$PATH_REWARD" \
                "${rma_tool_args[@]}" --num-envs "$NUM_ENVS" \
                --iterations "${RMA_ITERATIONS:-300}" --seed "${t_seed:-1}" \
                ${start_args[@]+"${start_args[@]}"}
        done
        ;;
    evaluate)
        [ $# -ge 2 ] || { echo "evaluate needs one or more checkpoint paths" >&2; exit 2; }
        make_scenarios
        set_name="$(basename "$SCENARIOS" .json)${CLIP_ACTIONS:+_clip$CLIP_ACTIONS}"
        set_name+="${PROBE:+_probe-$PROBE}"
        if [ "${OBJECT_DIAGNOSTICS:-0}" = 1 ]; then set_name+="_objectdiag"; fi
        for checkpoint in "${@:2}"; do
            run="$(basename "$(dirname "$checkpoint")")"
            name="${run}_$(basename "$checkpoint" .pt)"
            # Multi-tool runs ("_tools<K>_" in the name) are evaluated tool by tool with
            # mesh parts; "_geo_" runs observe the tool's geometry (evaluated on the
            # fixed cloud, also when trained with aug_); "_lstm_", "_pointnet_",
            # "_pointnet64_", "_pointnet64_xyz_", "_lstm_pointnet64_xyz_",
            # "_rma_tcn_" and "_rma_" select the policy network (the order of the cases
            # is policy_from_run_name's: students of a pointnet64_xyz teacher are rma).
            geometry=()
            case "$run" in *_geo_*) geometry=(--geometry-obs) ;; esac
            case "$run" in
                *_rma_tcn_*) geometry+=(--policy rma_tcn) ;;
                *_rma_*) geometry+=(--policy rma) ;;
                *_lstm_pointnet64_xyz_*) geometry+=(--policy lstm_pointnet64_xyz) ;;
                *_pointnet64_xyz_*) geometry+=(--policy pointnet64_xyz) ;;
                *_pointnet64_*) geometry+=(--policy pointnet64) ;;
                *_pointnet_*) geometry+=(--policy pointnet) ;;
                *_lstm_*) geometry+=(--policy lstm) ;;
            esac
            case "$run" in
                *_tools[0-9]*_*)
                    for tool in $EVAL_TOOLS; do
                        python scripts/evaluate_path.py --panda-xml "$PANDA_XML" \
                            --scenarios "$SCENARIOS" --checkpoint "$checkpoint" \
                            --tool-seed "$tool" --mesh-parts ${geometry[@]+"${geometry[@]}"} \
                            ${CLIP_ACTIONS:+--clip-actions "$CLIP_ACTIONS"} ${PROBE:+--probe "$PROBE"} \
                            ${SAVE_HIDDEN:+--save-hidden "$SAVE_HIDDEN"} ${object_diagnostics[@]+"${object_diagnostics[@]}"} \
                            ${START_POSTURE:+--start-posture "$START_POSTURE"} \
                            --out "outputs/eval/${name}_tool${tool}_${set_name}_$stamp"
                    done
                    ;;
                *)
                    python scripts/evaluate_path.py --panda-xml "$PANDA_XML" \
                        --scenarios "$SCENARIOS" --checkpoint "$checkpoint" \
                        --tool-seed "$TOOL_SEED" ${geometry[@]+"${geometry[@]}"} \
                        ${CLIP_ACTIONS:+--clip-actions "$CLIP_ACTIONS"} ${PROBE:+--probe "$PROBE"} \
                        ${SAVE_HIDDEN:+--save-hidden "$SAVE_HIDDEN"} ${object_diagnostics[@]+"${object_diagnostics[@]}"} \
                        ${START_POSTURE:+--start-posture "$START_POSTURE"} \
                        --out "outputs/eval/${name}_${set_name}_$stamp"
                    ;;
            esac
        done
        ;;
    summarize)
        python scripts/summarize_path_evals.py outputs/eval/*/ --scenarios "$SCENARIOS" \
            --out "outputs/eval_summaries/$(basename "$SCENARIOS" .json)_$stamp.json"
        ;;
    contacts)
        python scripts/check_tool_contacts.py --panda-xml "$PANDA_XML" --mesh-parts \
            --tool-seeds $CONTACT_TOOLS \
            --out "outputs/contact_check/$stamp/summary.json"
        ;;
    benchmark)
        python scripts/benchmark_training.py --panda-xml "$PANDA_XML" \
            --out "outputs/benchmark/$stamp/benchmark.json" $BENCH_ARGS
        ;;
    render)
        # Rollout videos: run.sh render --tool-seed 203 --run memory=CKPT --run geometry=CKPT
        # ... --out outputs/videos/<name>.mp4 (see scripts/render_rollouts.py).
        make_scenarios
        python scripts/render_rollouts.py --panda-xml "$PANDA_XML" --scenarios "$SCENARIOS" "${@:2}"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
echo "Stage $stage finished"
