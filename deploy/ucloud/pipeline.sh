#!/usr/bin/env bash
# Run a plan of stages unattended and stop at the first failure.
#
#   bash deploy/ucloud/pipeline.sh PLAN [--stop]
#
# PLAN is a text file with one command per line, run from the repository root in
# order, for example:
#
#   bash deploy/ucloud/run.sh check
#   NUM_ENVS=16384 SEEDS="1 2 3" bash deploy/ucloud/run.sh train
#
# Blank lines and lines starting with # are skipped. Keep the plan outside the
# repository (e.g. /work/<folder>/plan.txt) so writing it changes no code.
#
# setup.sh runs first (SKIP_SETUP=1 skips it). Progress goes to
# outputs/ucloud_logs/pipeline_<timestamp>.log and the status to
# outputs/ucloud_logs/pipeline_<timestamp>.status, copied to pipeline_latest.status:
# "RUNNING <k>/<n>: <command>" while working, then "DONE <n>/<n>" or
# "FAILED <k>/<n> (exit <code>): <command>". Both are on the persistent /work mount.
#
# With --stop the job ends when the plan ends, whether it passed or failed, so no
# GPU idles: in a UCloud batch job the job ends with this script anyway; in a
# web-terminal job the container's main process is signalled (STOP_GRACE seconds
# after the status is written, default 30); if the job survives that, the log says
# so and it must be stopped by hand. In a batch job the plan file is renamed to
# <plan>.used-<timestamp>, and a copy of every plan is kept next to its log.
set -uo pipefail

plan="${1:?usage: pipeline.sh PLAN [--stop]}"
stop=0
[ "${2:-}" = "--stop" ] && stop=1
[ -f "$plan" ] || { echo "Plan not found: $plan" >&2; exit 2; }
plan="$(cd "$(dirname "$plan")" && pwd)/$(basename "$plan")"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
mkdir -p outputs/ucloud_logs
stamp="$(date +%Y%m%d-%H%M%S)"
log="outputs/ucloud_logs/pipeline_${stamp}.log"
status_file="outputs/ucloud_logs/pipeline_${stamp}.status"
latest="outputs/ucloud_logs/pipeline_latest.status"
exec > >(tee -a "$log") 2>&1

mapfile -t steps < <(grep -vE '^[[:space:]]*(#|$)' "$plan")
total=${#steps[@]}
[ "$total" -gt 0 ] || { echo "Plan has no commands: $plan" >&2; exit 2; }

set_status() {
    echo "$1" > "$status_file"
    cp "$status_file" "$latest"
    echo "[pipeline $(date +%H:%M:%S)] $1"
}

finish() {
    local code=$1
    if [ "$stop" = 1 ]; then
        echo "[pipeline] Ending the job (exit $code)."
        if [ -z "${UCLOUD_BATCH:-}" ] && [ "$$" != 1 ]; then
            # Web-terminal job: give the agent a moment to read the status, then end
            # the container by signalling its main process.
            # PID 1 ignores signals it has no handler for, so check that it went.
            sleep "${STOP_GRACE:-30}"
            kill -TERM 1 2>/dev/null
            sleep 20
            echo "[pipeline] The job is still running: stop it by hand on its UCloud page." >&2
        fi
    fi
    exit "$code"
}

echo "Pipeline, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), plan $plan, log $log"
echo "Steps:"
printf '  %s\n' "${steps[@]}"
cp "$plan" "outputs/ucloud_logs/pipeline_${stamp}.plan"
if [ -n "${UCLOUD_BATCH:-}" ]; then
    # A batch job runs a plan found on /work; rename it so a later batch job does
    # not run the same plan again by accident.
    mv "$plan" "$plan.used-$stamp"
fi

if [ "${SKIP_SETUP:-0}" != 1 ]; then
    set_status "RUNNING setup"
    if ! bash "$HERE/setup.sh"; then
        set_status "FAILED setup"
        finish 1
    fi
fi

for i in "${!steps[@]}"; do
    k=$((i + 1))
    cmd="${steps[$i]}"
    set_status "RUNNING $k/$total: $cmd"
    bash -c "$cmd"
    code=$?
    if [ "$code" != 0 ]; then
        set_status "FAILED $k/$total (exit $code): $cmd"
        finish "$code"
    fi
done
set_status "DONE $total/$total"
finish 0
