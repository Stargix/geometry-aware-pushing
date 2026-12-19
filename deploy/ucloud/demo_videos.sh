#!/usr/bin/env bash
# Clips for the interactive demo (scripts/render_demo.py): one push per test tool and policy.
#
#   [SHARD=K/N] bash deploy/ucloud/demo_videos.sh [OUT] [LIMIT]   # default outputs/demo; LIMIT: clips (pilot)
#   STATES=1: also record each clip's 3D motion (OUT/3d); STATES=only: only the 3D motion and the
#   outcome, no video (for clips whose videos exist: copy OUT/3d next to them); CLIPS='pattern,...':
#   only matching clips
#
# Run in a job after setup.sh. Safe to run again: recorded clips are kept, so an interrupted
# recording continues where it stopped. SHARD splits the clips between N jobs that record into
# the same folder at the same time (job K takes clip numbers K modulo N; default 0/1, all).
# The policies are fixed here (see render_demo.py's docstring for why these seeds); the path
# set is the protocol's evaluation set.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:-outputs/demo}"
LIMIT="${2:-}"
WORK="${WORK_DIR:-$(dirname "$PWD")}"
PYTHON="${VENV_DIR:-$WORK/venv-pushing}/bin/python"
PANDA_XML="${PANDA_XML:-${MENAGERIE_DIR:-$WORK/mujoco_menagerie}/franka_emika_panda/panda_nohand.xml}"
RUNS=outputs/runs/panda_pushing
PATHS=outputs/scenarios/path_eval_seed2002_n128.json
NEW_PATHS=outputs/scenarios/new_paths_seed2002_n128.json

mkdir -p outputs/ucloud_logs
log="outputs/ucloud_logs/demo_videos_$(date +%Y%m%d-%H%M%S)-$(hostname)-$$.log"  # jobs on other machines can share a PID
exec > >(tee -a "$log") 2>&1
echo "Demo clips${STATES:+ with 3D}${CLIPS:+ ($CLIPS)}, shard ${SHARD:-0/1}, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), log $log"

# MIG slices have no OpenGL: fall back to software rendering if EGL does not work.
probe='import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco/>")
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); r.render(); r.close()'
if MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$PYTHON" -c "$probe"; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
else
    echo "EGL rendering does not work here: using OSMesa (software)"
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq libosmesa6
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
    "$PYTHON" -c "$probe"
fi

# v10's critic + curriculum policy, training seed 2 (the run folder, read on UCloud).
final="$RUNS/2026-12-05_10-57-55_stretch_path_limit_cs0.5_pc_tc_geo_lstm_pointnet64_xyz_ent0.002_tools256_ca057f5a5ad3_seed2/model_999.pt"
# v16's varied-path policy, training seed 3: exactly one run must match.
found=($RUNS/20*_stretch_path_limit_cs0.5_pc_tc_vp_geo_lstm_pointnet64_xyz_ent0.002_tools256_*_seed3/model_999.pt)
if [ ${#found[@]} != 1 ] || [ ! -f "${found[0]}" ]; then
    echo "Expected one varied-path seed-3 checkpoint, found: ${found[*]}" >&2
    exit 1
fi
varied="${found[0]}"
for file in "$final" "$varied" "$PATHS" "$NEW_PATHS" "$PANDA_XML"; do
    [ -f "$file" ] || { echo "Missing: $file" >&2; exit 1; }
done
echo "final:  $final"
echo "varied: $varied"

"$PYTHON" scripts/render_demo.py --panda-xml "$PANDA_XML" --paths "$PATHS" --new-paths "$NEW_PATHS" \
    --final "$final" --varied "$varied" --eval-root outputs/eval --out "$OUT" \
    --shard "${SHARD:-0/1}" ${LIMIT:+--limit "$LIMIT"} $(case "${STATES:-}" in "") ;; only) echo --states-only ;; *) echo --states ;; esac) ${CLIPS:+--clips "$CLIPS"}
du -sh "$OUT"
