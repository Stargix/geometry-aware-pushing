#!/usr/bin/env bash
# Build (or reuse) the training environment on UCloud.
#
# Run from a UCloud job with the folder holding this repository mounted under
# /work. Everything is installed next to the repository, so the environment
# survives between jobs; only the first run downloads packages. Safe to rerun.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${WORK_DIR:-$(dirname "$REPO")}"
VENV="${VENV_DIR:-$WORK/venv-pushing}"
MENAGERIE="${MENAGERIE_DIR:-$WORK/mujoco_menagerie}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$WORK/.uv-python}"
export PATH="$WORK/.uv-bin:$PATH"

echo "Repository: $REPO"
echo "Environment: $VENV"

# MuJoCo needs these OpenGL/EGL libraries; UCloud containers start without them,
# so every new job (batch jobs included) installs them here.
missing=0
for lib in libEGL.so.1 libGL.so.1 libOpenGL.so.0; do
    ldconfig -p | grep -q "$lib" || missing=1
done
if [ "$missing" = 1 ]; then
    SUDO=""
    [ "$(id -u)" -ne 0 ] && SUDO="sudo"
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq libegl1 libgl1 libopengl0
fi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/.uv-bin" INSTALLER_NO_MODIFY_PATH=1 sh
fi

if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12 "$VENV"
fi
# B200 (Blackwell, sm_100) needs PyTorch wheels built for CUDA 12.8 or newer.
# Pinned versions (deploy/ucloud/constraints.txt) keep every job on the same stack.
CONSTRAINTS="$REPO/deploy/ucloud/constraints.txt"
uv pip install --python "$VENV/bin/python" torch --index-url "$TORCH_INDEX" -c "$CONSTRAINTS"
uv pip install --python "$VENV/bin/python" "mjlab==1.6.0" -e "$REPO[dev]" \
    --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match -c "$CONSTRAINTS"
# Environments built before the pins may hold mujoco-core (pulled in by mjviser
# 0.0.17) next to mujoco: remove it and restore mujoco's own files, which a second
# MuJoCo distribution may have overwritten.
if uv pip show --python "$VENV/bin/python" mujoco-core >/dev/null 2>&1; then
    echo "Removing mujoco-core and reinstalling mujoco 3.11.0"
    uv pip uninstall --python "$VENV/bin/python" mujoco-core
    uv pip install --python "$VENV/bin/python" --reinstall-package mujoco "mujoco==3.11.0" \
        -c "$CONSTRAINTS"
fi

if [ ! -f "$MENAGERIE/franka_emika_panda/panda_nohand.xml" ]; then
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/google-deepmind/mujoco_menagerie.git "$MENAGERIE"
    git -C "$MENAGERIE" sparse-checkout set franka_emika_panda
fi
git -C "$MENAGERIE" rev-parse HEAD > "$WORK/menagerie_commit.txt"

"$VENV/bin/python" "$REPO/deploy/ucloud/gpu_check.py"
echo "Setup complete. Menagerie commit: $(cat "$WORK/menagerie_commit.txt")"
