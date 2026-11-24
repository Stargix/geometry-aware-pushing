#!/usr/bin/env bash
# Entry point for a UCloud batch job, which takes no arguments.
#
# If a plan file exists (PLAN, default /work/<folder>/plan.txt next to the
# repository), run it with pipeline.sh: setup, then every command in order,
# stopping at the first failure; the job ends with the plan either way.
# Otherwise set up and run the single run.sh stage given below (edit the
# settings before submitting).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(cd "$HERE/../../.." && pwd)"
PLAN="${PLAN:-$WORK/plan.txt}"
if [ -f "$PLAN" ]; then
    export UCLOUD_BATCH=1  # the job ends when this script does; no need to signal it
    exec bash "$HERE/pipeline.sh" "$PLAN" --stop
fi

export STAGE="${STAGE:-check}"      # check | sweep | starts | smoke | train | evaluate | summarize | contacts | benchmark
export SEEDS="${SEEDS:-1 2 3}"      # used by train
export CHECKPOINT="${CHECKPOINT:-}" # used by evaluate; several paths separated by spaces

bash "$HERE/setup.sh"
# CHECKPOINT is split on spaces on purpose, so several checkpoints can be given.
bash "$HERE/run.sh" "$STAGE" $CHECKPOINT
