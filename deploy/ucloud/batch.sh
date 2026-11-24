#!/usr/bin/env bash
# Entry point for a UCloud batch job, which takes no arguments.
#
# Plans: the job claims the first plan it finds, /work/<folder>/plan.txt or else
# /work/<folder>/plans/*.txt in name order, by renaming it to
# <plan>.used-<timestamp>-<pid> (a rename succeeds for one job only, so several jobs
# started together each take a different plan, and no plan runs twice). It then
# runs the plan with pipeline.sh: setup, every command in order, stop at the first
# failure; the job ends with the plan either way.
#
# Without a plan, set up and run the single run.sh stage given below (edit the
# settings before submitting).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(cd "$HERE/../../.." && pwd)"
PLAN_DIR="${PLAN_DIR:-$WORK/plans}"
shopt -s nullglob
for plan in "$WORK/plan.txt" "$PLAN_DIR"/*.txt; do
    [ -f "$plan" ] || continue
    claimed="$plan.used-$(date +%Y%m%d-%H%M%S)-$$"
    if mv "$plan" "$claimed" 2>/dev/null; then
        echo "Claimed plan $plan"
        export UCLOUD_BATCH=1  # the job ends when this script does
        exec bash "$HERE/pipeline.sh" "$claimed" --stop
    fi
done

export STAGE="${STAGE:-check}"      # check | sweep | starts | smoke | train | evaluate | summarize | contacts | benchmark
export SEEDS="${SEEDS:-1 2 3}"      # used by train
export CHECKPOINT="${CHECKPOINT:-}" # used by evaluate; several paths separated by spaces

bash "$HERE/setup.sh"
# CHECKPOINT is split on spaces on purpose, so several checkpoints can be given.
bash "$HERE/run.sh" "$STAGE" $CHECKPOINT
