#!/usr/bin/env bash
# Entry point for a UCloud batch job, which takes no arguments: set up (or reuse)
# the environment, then run one run.sh stage. Edit the settings below before
# submitting; any other run.sh variable (NUM_ENVS, ITERATIONS, ...) can be added.
set -euo pipefail

export STAGE="${STAGE:-check}"      # check | sweep | smoke | train | evaluate
export SEEDS="${SEEDS:-1 2 3}"      # used by train
export CHECKPOINT="${CHECKPOINT:-}" # used by evaluate

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/setup.sh"
bash "$HERE/run.sh" "$STAGE" ${CHECKPOINT:+"$CHECKPOINT"}
