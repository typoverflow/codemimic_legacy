# CodeMimic build log

What has been built so far, how it fits together, and how to run it.
(High-level goals and milestone tracking live in `PLAN.md`; this file is the
engineering record.)

## What this is

An RL pipeline that finetunes a VLM **coding agent** on human teleoperation
data: given demo video frames + a language instruction, the model writes a
closed-loop Python policy (`policy(obs) -> 12-dim action`, `terminate(obs) ->
bool`). Reward = reset RoboCasa to the demo's exact initial state, execute the
generated code, and score action similarity + final-state match + task success.

Stack: **slime** (Ray + Megatron + SGLang RL framework, submodule) ·
**RoboCasa365** (kitchen sim, submodule) · **Qwen3-VL-8B-Instruct** (policy
model) · LeRobot-v3 `robocasa365-pretrain-atomic` (7,356 episodes / 65 atomic
tasks, in `data/`).

## Repository layout

```
codemimic/                      project package (all our code — the submodules are unmodified)
├── episode_store.py       loader for the unified per-episode store (stdlib+numpy only)
├── data/                  dataset preparation (runs in the `prep` env)
│   ├── v3_reader.py       reads the LeRobot-v3 mirror with pyarrow+pyav only (no lerobot)
│   ├── download_extras.py streams RoboCasa365 Box tars, extracts ONLY extras/ (reset data)
│   ├── build_store.py     builds artifacts/episodes/ from the v3 mirror + extras (+ --verify)
│   └── frame_decode.py    prompt-frame sampling from the store's per-episode clips (pyav)
├── sim/                   simulator reward service (runs in the `sim` env)
│   ├── action_order.py    LeRobot [base4,mode1,pos3,aa3,grip1] ↔ robosuite [pos3,rot3,grip1,base4,mode1]
│   ├── reset.py           exact reset-to-demo recipe + fixture Python-state snapshot/restore
│   ├── obs_api.py         the obs dict generated code receives (proprio + 3 upright RGB images)
│   ├── executor.py        sandboxed exec of generated code (numpy/cv2/math, per-call timeouts)
│   ├── reward.py          0.5·success + 0.3·final_state + 0.2·action_sim (coverage-gated)
│   ├── worker.py          worker process: env cache + same-episode ms-level reset fast path
│   ├── server.py          FastAPI POST /evaluate, episode-hash affinity routing to workers
│   └── client.py          httpx client (importable in the train container; no sim deps)
├── rl/                    slime integration (runs in the `train` container)
│   ├── prompts.py         system prompt (obs/action contract doc) + user turn + code extraction
│   ├── build_dataset.py   train/eval parquet for slime --prompt-data (<image> placeholders)
│   ├── reward_rm.py       slime --custom-rm-path: extract code -> POST sim service -> reward
│   ├── wandb_log.py       rollout/eval log hooks: sim stats (components, terminated_by,
│   │                      divergence, wall time) -> wandb as rollout/sim/* and eval/*/sim/*
│   ├── config.yaml        slime --custom-config-path (sim URL, timeouts)
│   └── run_codemimic_grpo.sh   GRPO launch script (adapted from slime's geo3k example)
├── slime_ext/
│   └── qwen3_vl.py        NATIVE Qwen3-VL training support for slime (see below)
└── eval/
    ├── replay_check.py    M1: reset + GT-action replay fidelity across all tasks
    ├── service_check.py   M2: reward service probes (GT-replay / zero / garbage / hang)
    ├── throughput_check.py M2: GRPO-shaped load test
    └── offline_eval.py    M3: frozen-model baseline through the full prompt->sim path

scripts/setup_sim_env.sh   creates envs/sim (robocasa + robosuite + service deps)
tests/test_reward_rm.py    CPU contract test for the custom RM (mocked sim + samples)
third_party/{slime,robocasa}  submodules (both byte-identical to upstream)
third_party/robosuite      source clone (robocasa requires master; gitignored)
data -> /scratch/.../toolvla/data   the LeRobot-v3 mirror (symlink; prep-time source ONLY)
artifacts/                 generated data (gitignored):
    episodes/              THE unified per-episode store (8.2 GB, 7356 episodes):
        manifest.parquet   enumeration cache (uid, task, instruction, length)
        <Task>/<uid>/      episode.json (metadata + env_kwargs snapshot; written last =
                           completeness marker) · episode.npz (states + GT actions both
                           orderings) · ep_meta.json · model.xml.gz ·
                           frames/<cam>_{first,last}.jpg · videos/<cam>.mp4 (3 cams)
    rl_data/{train,eval}.parquet + frames/, replay_check.jsonl, offline_eval.jsonl
outputs/                   run logs (gitignored): grpo_smoke.log, sim_server.log, ...
models/                    Qwen3-VL-8B-Instruct (17 GB), Qwen3.5-35B-A3B (67 GB)
envs/                      uv venvs: sim (py3.11, robocasa pins), prep (pyarrow/pyav)
```

## The three execution contexts

Dependency conflicts force isolation (robocasa hard-pins `mujoco==3.3.1`,
`numpy==2.2.5`, `lerobot==0.3.3`; slime needs a Megatron+SGLang stack):

1. **sim** — `envs/sim` (uv, py3.11): robocasa + robosuite(source) installed
   `--no-deps` style (no lerobot/tianshou). Runs the reward service on the host.
   Create with `scripts/setup_sim_env.sh`.
2. **prep** — `envs/prep` (uv, py3.12): pyarrow/pandas/pyav/httpx. Reads the v3
   mirror directly; no lerobot needed anywhere at runtime.
3. **train** — docker `slimerl/slime:latest` as container `codemimic-train`
   (`--network host --ipc host --shm-size 32g --ulimit nofile=1048576:1048576`
   -v /data -v /scratch; slime installed editable from the submodule + httpx).
   **Do not `pip install -U transformers`** (see gotchas).

## How to run

```bash
# sim reward service (host, survives session restarts)
MUJOCO_GL=egl setsid nohup envs/sim/bin/python -m codemimic.sim.server \
    --workers 8 --port 8100 > outputs/sim_server.log 2>&1 < /dev/null &
curl -s localhost:8100/health

# data prep (idempotent; already done for all 7356 episodes)
envs/prep/bin/python -m codemimic.data.download_extras   # extras cache (only for rebuilds from scratch)
envs/prep/bin/python -m codemimic.data.build_store --workers 12
envs/prep/bin/python -m codemimic.data.build_store --verify
envs/prep/bin/python -m codemimic.rl.build_dataset --tasks CloseDrawer,CloseMicrowave,CloseCabinet,TurnOnMicrowave,OpenDrawer

# verification suites
MUJOCO_GL=egl envs/sim/bin/python -m codemimic.eval.replay_check --per-task 2
envs/sim/bin/python -m codemimic.eval.service_check --episodes ep00636,ep06718,ep01065
envs/prep/bin/python tests/test_reward_rm.py

# frozen-model baseline (serve any VLM with sglang, then:)
envs/prep/bin/python -m codemimic.eval.offline_eval --n-episodes 10 --k 4 --tasks ...

# GRPO training (sim service must be up)
docker exec -d codemimic-train bash -c \
  "bash /data/cgao304/dev/agentic/coda/codemimic/rl/run_codemimic_grpo.sh > /scratch/cgao304/dev/agentic/coda/outputs/grpo_smoke.log 2>&1"
```

## Milestones completed (all on 2026-08-20)

- **M0 — scaffold + environments.** Submodules, package, sim env, kitchen
  assets (~15.5 GB), docker image, model weights. Verified with a headless
  CloseDrawer env smoke test (EGL render, 3×256×256 cams).
- **M1 — data prep + replay verification.** The v3 mirror has NO simulator
  reset data; per-episode `extras/` (`ep_meta.json`, `model.xml.gz`,
  `states.npz`) were streamed out of the official Box tars (extras-only, 1.6 GB,
  65/65 tasks) and joined via `source_prefix`+`source_episode_index` —
  **7356/7356 episodes** indexed and bundled. Replay sweep (2 eps × 65 tasks):
  final-state-success **92.3%**, GT-action replay success **90.0%**; resets
  4–12 s, replay ~30 Hz. The 6 final-state check failures are stateful-fixture
  tasks (microwave/blender/coffee) whose Python-side state only advances
  through `env.step` — success still fires during real execution.
- **M2 — sim reward service.** Worker pool with episode-affinity routing (one
  expensive scene compile per GRPO group, then ms-level `set_state` resets),
  sandboxed executor, component reward. Hand-written reference policies were
  descoped (user decision — too hard under the proprio+image-only contract);
  validated instead with probes: GT-actions-embedded-as-code scores ≈ 1.0
  end-to-end, zero policy 0.02–0.05, garbage/raiser/hang 0.0 with the server
  surviving. Throughput: ~38 s per worst-case eval per worker, linear in
  workers. **Bug found & fixed**: the cached-scene fast path leaked Python-side
  fixture state between evaluations (a microwave turned on by one candidate
  stayed on → free success for the next) — workers now snapshot/restore
  pristine fixture state around every fast-path reset.
- **M3 — frozen-model baseline (Qwen3-VL-8B-Instruct, user's model choice).**
  10 eps × k=4 over 5 tasks: parsed 100%, exec_ok 67.5%, reward mean 0.024
  (max 0.092), success 0%, and 100% of episode groups with nonzero within-group
  reward variance → **GO** for RL (dense signal exists; SFT cold-start likely
  valuable later given 0% success).
- **M4 — slime GRPO end-to-end on Qwen3-VL-8B.** Because slime only natively
  trains Qwen3.5-VL, `codemimic/slime_ext/qwen3_vl.py` adds Qwen3-VL support
  entirely outside the submodule: HF→Megatron weight loader (registered into
  slime's table at `--spec` import), model provider (Megatron dense Qwen3-8B
  tower + replicated HF ViT), Qwen3-VL's interleaved MRoPE (reuses the Qwen3.5
  rotary class), and **deepstack** injection (vision features added to the
  outputs of the first 3 decoder layers via forward hooks, mirroring HF).
  Single-turn rollouts use slime's default multimodal path; the reward is a
  `--custom-rm-path` that calls the sim service. 20-rollout smoke run
  (8 episodes × 4 samples/step, TP=2/DP=4, 5-task subset) completed in ~2 h:
  train-vs-rollout logprob abs-diff ≈ **0.010** every step (deepstack/MRoPE/
  weight-map parity), held-out eval reward **0.0246 → 0.0325 → 0.0372**
  (+51% relative in 20 steps at lr 1e-6), truncation → 0. Per cycle: rollout
  274 s (95%, generation+sim), train step 8 s.

## Design decisions

- **Generated-code obs contract** (user decision): proprio + camera images
  ONLY — no privileged object poses. `obs = {"t", "proprio": {base_pos,
  base_quat, eef_pos_rel, eef_quat_rel, gripper_qpos}, "images":
  {agentview_left, agentview_right, eye_in_hand}}` (uint8 HWC upright).
  Actions returned in LeRobot ordering; the executor converts to robosuite
  ordering before `env.step`.
- **Reward**: `0.5·success_any + 0.3·exp(−50·mean qpos err vs GT final state)
  + 0.2·mean_t exp(−2·‖a_t−a_gt‖²)`, action term gated on
  `steps ≥ 0.5·T_gt` (anti do-nothing), exceptions penalized, success counted
  at ANY executed step (stateful fixtures). GT final state is the demo's
  recorded `states[-1]`, never a replay product.
- **Every episode is an independent training sample** (user decision) — task
  identity is kept only for env construction.
- **Unified per-episode store** (user decision, 2026-08-21): all runtime data
  lives in `artifacts/episodes/` — one directory per episode, loaded solely
  via `codemimic.episode_store`. The LeRobot-v3 mirror is a prep-time source ONLY
  (research: v3 cannot represent per-episode blobs / variable-D states, and
  its shared-chunk layout is wrong for RL's random per-episode access;
  robomimic/RoboCasa/GR00T all keep sim-reset data episode-native). Low-dim
  arrays packed in `episode.npz`; first/last stills + full per-episode clips
  kept per camera; prompt frames are decoded from the clips at dataset-build
  time.
- **Single-turn GRPO first**; multi-turn execute→feedback→revise is phase 2.
- **Forks stay clean**: both submodules are byte-identical to upstream; all
  extensions live in `codemimic/` and hook in via import-path arguments
  (`--custom-rm-path`, `--spec`, `--custom-config-path`) plus two runtime
  registry patches applied on import (loader table, vocab unpadder).

## Gotchas / hard-won fixes (do not rediscover these)

1. **transformers pin**: the slime image ships 5.12.1; upgrading to ≥5.15
   crashes sglang on import (`qwen3_asr` config double-registration). The
   geo3k example's `pip install -U transformers` line must NOT be run.
2. **Docker fd limit**: default `nofile=1024` kills the raylet mid-run
   ("Too many open files", node marked dead) — run the container with
   `--ulimit nofile=1048576:1048576`.
3. **`--ref-load` workaround**: slime's arg validation checks
   `supports_hf_weight_loading()` before our `--spec` module registers the
   qwen3_vl loader and nulls `--load`; it falls back to `--ref-load`, so we
   point that at the same HF dir (KL off → no ref model instantiated).
4. **Vocab padding at TP>1**: Megatron pads vocab 151936→152064 at TP=2;
   slime's export unpadder only matches un-prefixed param names, so our
   `language_model.`-nested embedding reached sglang unsliced (assertion in its
   weight loader). Patched via `codemimic.slime_ext.qwen3_vl.register()`.
5. **Deepstack constraints**: injection requires CP=1 and NO sequence-parallel;
   plain TP is fine (TP=2 halves optimizer memory and shards logits — this is
   what fixed the train-step OOMs, together with `--use-dynamic-batch-size
   --max-tokens-per-gpu 6144`, ViT gradient checkpointing, and
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
6. **Stateful fixtures**: `sim.set_state_from_flattened` does not restore
   Python-side fixture state (microwave on/off, timers). Workers snapshot
   scalar fixture attributes after each pristine `reset_to` and restore them
   before every cached-scene reuse.
7. **Action ordering**: the LeRobot `action` column and robosuite's
   `env.step` use different 12-dim orderings — always convert via
   `codemimic.sim.action_order` (validated by the GT-replay probe scoring ≈ 1.0).
8. **Robosuite images are vertically flipped** — `obs_api` un-flips.
9. **sglang rejects `n>1` with image inputs** — use k parallel n=1 requests
   (prefix cache makes them cheap).
10. **The kitchen scene XML must come from the demo** (`model.xml.gz` +
    `states[0]`): `ep_meta` alone re-samples object placements.
11. **Episode boundaries in the v3 shared mp4s are exclusive** (`[from_ts,
    to_ts)`): sampling a frame at exactly `t = duration` lands on the NEXT
    episode's first frame. The old bundle builder had this off-by-one — the
    6th prompt frame of nearly every M1 bundle was a different episode's
    scene (M3/M4 ran with it). The unified store cuts per-episode clips, so
    out-of-episode reads are impossible now.

## Current state / next steps (M5)

Running services: sim reward service (host, :8100), `codemimic-train` container.
The 20-step smoke run validated mechanics and showed a real learning signal;
next: scale to all 65 tasks with a curriculum ordered by baseline reward,
longer runs at higher lr with wandb (`WANDB_API_KEY` enables it in the launch
script), async rollouts (`train_async.py`) and a bigger sim worker pool (the
loop is 95% rollout-bound), SFT cold-start distillation if success stays flat,
then the multi-turn execute→feedback→revise phase (slime's
`geo3k_vlm_multi_turn` env contract).
