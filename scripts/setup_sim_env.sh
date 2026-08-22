#!/usr/bin/env bash
# Create the `sim` environment: robocasa + robosuite + the codemimic sim service deps.
# robocasa is installed --no-deps to skip its lerobot==0.3.3 and tianshou pins
# (both pull torch and are unused by the sim service; episode bundles are
# self-contained so lerobot is never needed at sim runtime).
set -euo pipefail
cd "$(dirname "$0")/.."

uv venv envs/sim --python 3.11 --allow-existing
source envs/sim/bin/activate

uv pip install -e third_party/robosuite
uv pip install --no-deps -e third_party/robocasa
# robocasa runtime deps (its setup.py list minus lerobot/tianshou), pins kept:
uv pip install "numpy==2.2.5" "numba==0.61.2" "scipy==1.15.3" "mujoco==3.3.1" \
    pygame Pillow opencv-python pyyaml pynput tqdm termcolor "imageio[ffmpeg]" \
    h5py lxml hidapi gymnasium
uv pip install -e ".[sim]"

python -m robocasa.scripts.setup_macros
python -c "import robocasa, mujoco, numpy; print('robocasa OK', mujoco.__version__, numpy.__version__)"
