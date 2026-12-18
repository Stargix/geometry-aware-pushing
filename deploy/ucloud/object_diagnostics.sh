#!/usr/bin/env bash
# Run paired diagnostics with v10's PointNet + LSTM checkpoints, without retraining.
# Usage: bash deploy/ucloud/object_diagnostics.sh OUT SCENARIOS CKPT [CKPT ...]
# The output directory must not exist. The scenarios must already be frozen.
set -euo pipefail
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 OUT SCENARIOS CKPT [CKPT ...]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
out="$1"
scenarios="$2"
shift 2
work="${WORK_DIR:-$(dirname "$repo")}"
python="${VENV_DIR:-$work/venv-pushing}/bin/python"
panda="${PANDA_XML:-${MENAGERIE_DIR:-$work/mujoco_menagerie}/franka_emika_panda/panda_nohand.xml}"
for file in "$python" "$panda" "$scenarios" "$@"; do
    [ -f "$file" ] || { echo "Missing: $file" >&2; exit 1; }
done
for checkpoint in "$@"; do
    case "$(basename "$(dirname "$checkpoint")")" in
        *_lstm_pointnet64_xyz_*_tools256_*) ;;
        *) echo "Expected a 256-tool LSTM PointNet checkpoint: $checkpoint" >&2; exit 1 ;;
    esac
done
mkdir "$out" || { echo "Output directory must be new: $out" >&2; exit 1; }
tools="${EVAL_TOOLS:-$("$python" -c 'from effector_geometry.protocol import SCALING_TEST_TOOLS; print(*SCALING_TEST_TOOLS)')}"
export PYTHONUNBUFFERED=1
for checkpoint in "$@"; do
    run="$(basename "$(dirname "$checkpoint")")"
    for tool in $tools; do
        for condition in normal object_disk_small object_disk_large object_square object_rectangle; do
            probe=()
            if [ "$condition" != normal ]; then probe=(--probe "$condition"); fi
            folder="$out/$condition/${run}_tool${tool}"
            "$python" scripts/evaluate_path.py --panda-xml "$panda" --scenarios "$scenarios" \
                --checkpoint "$checkpoint" --tool-seed "$tool" --mesh-parts \
                --policy lstm_pointnet64_xyz --geometry-obs --object-diagnostics \
                "${probe[@]}" --out "$folder"
        done
    done
done
for condition in object_disk_small object_disk_large object_square object_rectangle; do
    "$python" scripts/analyze_object_failures.py --baseline "$out/normal/*" \
        --probe "$out/$condition/*" --allow-unpaired --out "$out/${condition}_summary.json"
done
