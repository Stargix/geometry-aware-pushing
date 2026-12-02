#!/usr/bin/env bash
# Run several commands at once on one GPU and fail if any of them fails.
#
#   bash deploy/ucloud/parallel.sh 'COMMAND 1' 'COMMAND 2' ...
#
# For evaluations: one evaluate_path.py run simulates 128 worlds and leaves most
# of a B200 idle, so a plan line can run several evaluate stages side by side.
# Each command runs with bash -c from the repository root (globs and $(...) in it
# expand there). Starts are a few seconds apart, so every run.sh stage gets its own
# log file (named by the second it starts). Each command's exit code is printed.
set -uo pipefail

[ $# -ge 1 ] || { echo "usage: parallel.sh COMMAND..." >&2; exit 2; }
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
pids=()
for command in "$@"; do
    bash -c "$command" &
    pids+=($!)
    sleep "${PARALLEL_STAGGER:-3}"
done
status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "[parallel] command $((i + 1)) of $# finished"
    else
        code=$?
        echo "[parallel] command $((i + 1)) of $# FAILED (exit $code): ${*:$((i + 1)):1}" >&2
        status=1
    fi
done
exit "$status"
