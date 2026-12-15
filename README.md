# CodeMimic

RL-finetuning a VLM coding agent (Qwen3-VL-8B) to write closed-loop Python
policies that replicate RoboCasa365 teleoperation demos. The reward comes from
re-executing the generated code in the simulator from the demo's exact initial
state.

This file covers **how to build the environments**. For the architecture,
milestones, and gotchas see [`BUILD.md`](BUILD.md); for goals and roadmap see
[`PLAN.md`](PLAN.md).

## LIBERO with Fast-RUA

For task-balanced GRPO with replay-verified teleoperation resets and mixed success and motion rewards, see [CodeMimic mode for Fast-RUA](integrations/fast_rua/README.md). The instructions below cover the original RoboCasa setup.

## Prerequisites

- Linux host with NVIDIA GPUs (training uses 8), Docker with the NVIDIA
  container toolkit, and an EGL-capable driver for headless MuJoCo rendering.
- [`uv`](https://docs.astral.sh/uv/) for the Python venvs.
- ~100 GB free: kitchen assets (~15.5 GB), episode store (~8 GB), model
  weights (17 GB for Qwen3-VL-8B-Instruct).

## 1. Clone with submodules

```bash
git clone --recurse-submodules git@github.com:typoverflow/codemimic.git
cd codemimic
# robocasa requires robosuite master, which is not a submodule (gitignored source clone):
git clone https://github.com/ARISE-Initiative/robosuite third_party/robosuite
```

Both submodules (`third_party/slime`, `third_party/robocasa`) are kept
byte-identical to upstream — all project code lives in `codemimic/`.

## 2. Why three environments

Dependency pins conflict, so the code runs in three isolated contexts:

| Env     | Where                       | Python | Purpose                                             |
|---------|-----------------------------|--------|-----------------------------------------------------|
| `sim`   | `envs/sim` (uv venv)        | 3.11   | robocasa + robosuite; runs the reward service        |
| `prep`  | `envs/prep` (uv venv)       | 3.12   | dataset preparation / offline eval; no lerobot        |
| `train` | docker `codemimic-train`    | —      | slime (Ray + Megatron + SGLang) GRPO training         |

robocasa hard-pins `mujoco==3.3.1`, `numpy==2.2.5`, `lerobot==0.3.3`; slime
needs its own Megatron/SGLang stack — neither can live in the other's env.

## 3. `sim` environment

```bash
bash scripts/setup_sim_env.sh
```

This creates `envs/sim`, installs robosuite (editable, from source) and
robocasa (`--no-deps`, skipping its lerobot/tianshou pins), robocasa's real
runtime deps with the upstream pins, `codemimic[sim]` (fastapi/uvicorn/httpx/
opencv-headless/pyarrow), runs `robocasa.scripts.setup_macros`, and prints
`robocasa OK <mujoco> <numpy>` on success.

Then download the kitchen assets (one-time, ~15.5 GB):

```bash
envs/sim/bin/python -m robocasa.scripts.download_kitchen_assets
```

Smoke test (headless EGL render):

```bash
MUJOCO_GL=egl envs/sim/bin/python -m codemimic.eval.replay_check --per-task 1
```

## 4. `prep` environment

```bash
uv venv envs/prep --python 3.12
uv pip install --python envs/prep/bin/python -e ".[prep]"
```

Point `data/` at the LeRobot-v3 mirror of `robocasa365-pretrain-atomic`
(currently a symlink to `/scratch/.../toolvla/data`), then build the unified
per-episode store and the RL parquets:

```bash
envs/prep/bin/python -m codemimic.data.download_extras       # reset data from the official Box tars (1.6 GB)
envs/prep/bin/python -m codemimic.data.build_store --workers 12
envs/prep/bin/python -m codemimic.data.build_store --verify
envs/prep/bin/python -m codemimic.rl.build_dataset --tasks CloseDrawer,CloseMicrowave,CloseCabinet,TurnOnMicrowave,OpenDrawer
```

Outputs land in `artifacts/episodes/` and `artifacts/rl_data/` (gitignored).

## 5. `train` container

Download the policy model into `models/`:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct
```

Start the slime container (host networking so it can reach the sim service;
the fd ulimit is required or the raylet dies mid-run):

```bash
docker run -d --name codemimic-train --gpus all \
  --network host --ipc host --shm-size 32g \
  --ulimit nofile=1048576:1048576 \
  -v /data:/data -v /scratch:/scratch \
  slimerl/slime:latest sleep infinity

docker exec codemimic-train bash -c \
  "cd /data/cgao304/dev/agentic/codemimic/third_party/slime && pip install -e . && pip install httpx"
```

Adjust the `-v` mounts / paths in `codemimic/rl/run_codemimic_grpo.sh` if your
checkout lives elsewhere. **Do not `pip install -U transformers`** inside the
container — the image's 5.12.1 is required (newer versions crash sglang on
import).

## 6. Running

```bash
# 1. sim reward service on the host (survives session restarts)
MUJOCO_GL=egl setsid nohup envs/sim/bin/python -m codemimic.sim.server \
    --workers 8 --port 8100 > outputs/sim_server.log 2>&1 < /dev/null &
curl -s localhost:8100/health

# 2. sanity checks
envs/sim/bin/python -m codemimic.eval.service_check --episodes ep00636,ep06718,ep01065
envs/prep/bin/python tests/test_reward_rm.py

# 3. GRPO training inside the container (see the script header for scale knobs)
docker exec -d codemimic-train bash -c \
  "bash /data/cgao304/dev/agentic/codemimic/codemimic/rl/run_codemimic_grpo.sh > /data/cgao304/dev/agentic/codemimic/outputs/grpo.log 2>&1"
```

Set `WANDB_API_KEY` before launching to enable wandb logging.
