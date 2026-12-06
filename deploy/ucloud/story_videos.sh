#!/usr/bin/env bash
# Rollout videos (MP4 and GIF) that show the project's steps, successes and limits.
#
#   bash deploy/ucloud/story_videos.sh [OUT]      # default outputs/videos/story
#
# Tools, the path (curve 0), and training seed 1 are fixed here before any video is
# seen, so nothing is picked for a good outcome; each panel states this episode's
# outcome and the checkpoint's measured success on that tool. Run it after the protocol
# v12 evaluations, or the new tools' panels lack their measured success.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:-outputs/videos/story}"
WORK="${WORK_DIR:-$(dirname "$PWD")}"
PYTHON="${VENV_DIR:-$WORK/venv-pushing}/bin/python"
RUNS=outputs/runs/panda_pushing

# MIG slices have no OpenGL: fall back to software rendering if EGL does not work.
probe='import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco/>")
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); r.render(); r.close()'
if ! MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$PYTHON" -c "$probe"; then
    echo "EGL rendering does not work here: using OSMesa (software)"
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq libosmesa6
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
    "$PYTHON" -c "$probe"
fi

checkpoint() { # the one seed-1 run of a setting
    local found=($RUNS/$1_*_seed1/model_999.pt)
    if [ ${#found[@]} != 1 ] || [ ! -f "${found[0]}" ]; then
        echo "Expected one checkpoint for $1, found: ${found[*]}" >&2
        return 1
    fi
    echo "${found[0]}"
}
few="$(checkpoint '20*[0-9]_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools16')"
many="$(checkpoint '20*[0-9]_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256')"
long="$(checkpoint '20*_stretch_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools256')"
best="$(checkpoint '20*_stretch_path_limit_cs0.5_pc_tc_geo_lstm_pointnet64_xyz_ent0.002_tools256')"

render() { # name, then render_rollouts.py arguments
    EVAL_SEED=2002 EVAL_COUNT=128 bash deploy/ucloud/run.sh render --family curve --case 0 \
        --eval-root outputs/eval --gif --out "$OUT/$1.mp4" "${@:2}"
}

# The steps: a 31 cm tool on which the 16-tool policies failed.
render 1_steps --tool-seed 402 --columns 2 --run "16 training tools=$few" \
    --run "256 training tools=$many" --run "with longer tools=$long" --run "best policy=$best"
# What the policy relies on.
render 2_what_it_uses --tool-seed 206 --run "normal=$best" \
    --run "wrong shape shown=$best@probe=cloud_fixed" \
    --run "memory cleared=$best@probe=memory_reset"
# The limits: other objects than the training disk.
render 3_other_objects --tool-seed 200 --columns 2 --run "training disk=$best" \
    --run "smaller disk=$best@probe=object_disk_small" \
    --run "slippery disk=$best@probe=object_slippery" \
    --run "rectangle=$best@probe=object_rectangle"
# Protocol v12: the first tool of each new family, then all everyday tools.
panels=()
for item in "ordinary:7000" "ring:7100" "rake:7200" "notch:7300" "star:7400" "two arms:7500" \
    "side arm:7600" "loop:7700"; do
    panels+=(--run "${item%%:*}=$best@tool=${item##*:}")
done
render 4_new_tools --columns 4 "${panels[@]}"
panels=()
seed=7800
for name in spatula wrench cane brush ladle squeegee "paint roller" hoe racket key tongs mug; do
    panels+=(--run "$name=$best@tool=$seed")
    seed=$((seed + 1))
done
render 5_everyday_tools --columns 4 "${panels[@]}"
echo "Videos written to $OUT"
