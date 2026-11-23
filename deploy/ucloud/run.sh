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
STARTS_COUNT="${STARTS_COUNT:-4096}"
# Action limit at evaluation time; empty keeps the training limit (1.0).
CLIP_ACTIONS="${CLIP_ACTIONS:-}"
SEEDS="${SEEDS:-1 2 3}"
TOOL_SEED="${TOOL_SEED:-15}"
STARTS_FILE="${STARTS_FILE:-outputs/contact_starts/tool${TOOL_SEED}_seed${STARTS_SEED}_n${STARTS_COUNT}.pt}"
# Reserved for evaluation scenarios; never use it as a training seed.
EVAL_SEED="${EVAL_SEED:-1001}"
# Paths per type in the evaluation set. 32 gives about +/-8 points of sampling noise on
# a success rate near 75 %; 128 about +/-4. Keep one set per comparison.
EVAL_COUNT="${EVAL_COUNT:-32}"
if [ "$EVAL_COUNT" = 32 ]; then
    default_scenarios="outputs/scenarios/path_eval_seed${EVAL_SEED}.json"
else
    default_scenarios="outputs/scenarios/path_eval_seed${EVAL_SEED}_n${EVAL_COUNT}.json"
fi
SCENARIOS="${SCENARIOS:-$default_scenarios}"
# Extra check_path_push.py arguments for the gate, e.g. the best sweep settings:
# CHECK_ARGS="--lookahead 0.02 --gain 1 --speed 0.7 --reposition 35"
CHECK_ARGS="${CHECK_ARGS:-}"
# Tools for the contact check (generator seeds; the default ones fit the task's start
# posture, tools 1, 2, 4, 6, 7, 10 and 11 do not), and extra benchmark_training.py
# arguments, e.g. BENCH_ARGS="--envs 4096 8192 --splits 1 2".
CONTACT_TOOLS="${CONTACT_TOOLS:-15 3 5 8 9 12 13 14}"
BENCH_ARGS="${BENCH_ARGS:-}"
# Each setting takes several values; all combinations run in one simulation.
SWEEP_ARGS="${SWEEP_ARGS:---lookahead 0.015 0.02 0.03 --gain 0 1 2 --speed 0.5 0.7 1.0 --reposition 35 180}"

stage="${1:?usage: run.sh check|sweep|starts|smoke|train|evaluate CHECKPOINT...|summarize|contacts|benchmark}"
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
        python scripts/make_path_scenarios.py --seed "$EVAL_SEED" --count "$EVAL_COUNT" \
            --out "$SCENARIOS"
    fi
}

make_starts() {
    if [ ! -f "$STARTS_FILE" ]; then
        python scripts/make_contact_starts.py --panda-xml "$PANDA_XML" --tool-seed "$TOOL_SEED" \
            --count "$STARTS_COUNT" --seed "$STARTS_SEED" --out "$STARTS_FILE"
    fi
}
start_args=()
if [ -n "$CONTACT_STARTS" ]; then
    start_args=(--contact-starts "$STARTS_FILE" --contact-start-probability "$CONTACT_STARTS")
fi

case "$stage" in
    check)
        python deploy/ucloud/gpu_check.py
        python -m pytest -q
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
            --tool-seed "$TOOL_SEED" --num-envs "$NUM_ENVS" --iterations "$SMOKE_ITERATIONS" \
            --seed 0 --path-reward "$PATH_REWARD" ${ENTROPY_COEF:+--entropy-coef "$ENTROPY_COEF"} \
            ${start_args[@]+"${start_args[@]}"}
        ;;
    train)
        [ -z "$CONTACT_STARTS" ] || make_starts
        for seed in $SEEDS; do
            python scripts/train_pushing.py --panda-xml "$PANDA_XML" --task "$TASK" \
                --tool-seed "$TOOL_SEED" --num-envs "$NUM_ENVS" --iterations "$ITERATIONS" \
                --seed "$seed" --path-reward "$PATH_REWARD" \
                ${ENTROPY_COEF:+--entropy-coef "$ENTROPY_COEF"} ${start_args[@]+"${start_args[@]}"}
        done
        ;;
    evaluate)
        [ $# -ge 2 ] || { echo "evaluate needs one or more checkpoint paths" >&2; exit 2; }
        make_scenarios
        set_name="$(basename "$SCENARIOS" .json)${CLIP_ACTIONS:+_clip$CLIP_ACTIONS}"
        for checkpoint in "${@:2}"; do
            run="$(basename "$(dirname "$checkpoint")")"
            python scripts/evaluate_path.py --panda-xml "$PANDA_XML" --scenarios "$SCENARIOS" \
                --checkpoint "$checkpoint" --tool-seed "$TOOL_SEED" \
                ${CLIP_ACTIONS:+--clip-actions "$CLIP_ACTIONS"} \
                --out "outputs/eval/${run}_$(basename "$checkpoint" .pt)_${set_name}_$stamp"
        done
        ;;
    summarize)
        python scripts/summarize_path_evals.py outputs/eval/*/ --scenarios "$SCENARIOS" \
            --out "outputs/eval_summaries/$(basename "$SCENARIOS" .json)_$stamp.json"
        ;;
    contacts)
        python scripts/check_tool_contacts.py --panda-xml "$PANDA_XML" --tool-seeds $CONTACT_TOOLS \
            --out "outputs/contact_check/$stamp/summary.json"
        ;;
    benchmark)
        python scripts/benchmark_training.py --panda-xml "$PANDA_XML" \
            --out "outputs/benchmark/$stamp/benchmark.json" $BENCH_ARGS
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
echo "Stage $stage finished"
