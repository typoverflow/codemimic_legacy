# Plan fo this project

In this project, I want to use coding agent to write code to track human behaviors in teleoperation. 

The motivating is that, nowadays cap-x has already demonstrated that coding agents can write code to accomplish embodied tasks through multiple rounds of code-drafting -- interaction -- revising. However, purely improving the code through interaction is inefficient, plus typically we have human teleoperation demonstration of the task, and in this way the data is wasted. 

Another approach is using VLAs to fit on these teleoperation data. However, this is similar to letting the VLA to fit the answer without asking why human does so. 

I want you to do a project, which finetunes coding agents with a simulator and existing human teleoperation data on that simulator. The agent is given many video-action-instruction triplets, and it need to write the code so that when the simulator is reset to the initial state of that segment, the code can replicate the action sequence in the dataset. 

The code that the agent write is basically a piece of closed-loop function, which each time takes the observation from the simulator, and return the action. It should also come with a termination function that states that the execution should stop. 

Each time the agent write the code, we will use a simulator, reset the simulator to the initial state of that segment, apply the code, and compare 1) the generated actions to the ground-truth actions; and 2) the final state to the ground truth target state. Based on these we can calculate a reward, and use that reward to train the agent. 

This is analogous to training general coding agent -- the deliverable is still code, but the reward is given by the comparisons above, instead of the unit tests. 

Please help me to build the full pipeline. My suggestion is that, 
1) use `slime/` as the VLM RL framework. 
2) use robocasa and robocasa's datasets (for now focus on the lerobot-v3 format atomic task dataset data/robocasa365-pretrain-atomic)
3) add robocasa git@github.com:typoverflow/robocasa.git and slime git@github.com:typoverflow/slime.git in this repo and manage them wisely. you can use methods like git submodule to manage them; but if you have better options, please move forward. 

Please separate your building plan into steps. In the below, please detail on your planned steps and progress. 

---

# Build plan (Claude, 2026-08-20)

## Confirmed design decisions

- **Generated-code contract**: the program must define `policy(obs) -> np.ndarray(12)` (LeRobot action ordering) and `terminate(obs) -> bool`, where `obs = {"proprio": {base_pos, base_quat, eef_pos_rel, eef_quat_rel, gripper_qpos}, "images": {agentview_left, agentview_right, eye_in_hand}}` — **proprio + images only, no privileged object poses** (user decision). Exec namespace: numpy, cv2, math; per-call timeout; step budget 1.25× task horizon.
- **Base model**: Qwen3.5-35B-A3B (natively multimodal; the only VLM with full native slime training support via `scripts/models/qwen3.5-35B-A3B-vl.sh`).
- **RL scheme**: single-turn GRPO first (write code once per segment); multi-turn execute→feedback→revise loop is phase 2.
- **Reward**: `r = 0.5·success + 0.3·exp(−β·final-state error vs GT states[-1]) + 0.2·mean_t exp(−α‖a_t−a_gt_t‖²)` − penalties (no code block / exception); action term gated on `steps_executed ≥ 0.5·T_gt`. GT final state comes from the demo's recorded `states.npz[-1]`, never from re-replaying actions.

## Architecture

- `slime` and `robocasa` are **git submodules** under `third_party/` (both forks are byte-identical to upstream, so all project code lives in `codemimic/`; slime hooks are import-path strings — no fork edits). robosuite is cloned (source install required by robocasa) into `third_party/robosuite`.
- **Three dependency contexts** (robocasa hard-pins mujoco==3.3.1/numpy==2.2.5/lerobot==0.3.3, which conflicts with both slime's stack and reading the v3 mirror):
  1. `sim` env — uv venv, py3.11, robocasa pins; runs the **sim reward service** (FastAPI on 127.0.0.1:8100).
  2. `train` env — slime docker container (`slimerl/slime:latest`, `--network host`, mounts /data + /scratch); talks to the sim service over HTTP via a deps-free `codemimic/sim/client.py`.
  3. `prep` env — uv, modern pyarrow+pyav to read the v3 mirror without lerobot.
- **Sim reward service**: `POST /evaluate {episode_uid, code} → {reward, components, divergence_step, ...}`. N worker processes, requests routed by `hash(episode_uid)` so all GRPO candidates for one episode reuse one expensive `reset_to` (scene compile 5–20 s) and then reset in milliseconds via `sim.set_state_from_flattened`. Envs render offscreen (EGL, 3×256×256 cams) since generated code consumes images; workers spread across GPUs via `MUJOCO_EGL_DEVICE_ID`.
- **Reset-to-demo recipe** (from `robocasa/scripts/dataset_scripts/playback_dataset.py:165`): needs per-episode `extras/` (`ep_meta.json`, `model.xml.gz`, `states.npz`) which the local v3 mirror **lacks** — they are fetched from the official RoboCasa365 Box tars via `source_prefix` + `source_episode_index`.
- **Known traps handled**: LeRobot action ordering `[base4,mode1,pos3,aa3,grip1]` ≠ robosuite env ordering `[pos3,rot3,grip1,base4,mode1]` (`reorder_lerobot_action`); robosuite images vertically flipped; ep_meta alone re-samples object poses (need model.xml + states[0]).

## Milestones & progress

- [x] **M0 — Scaffold + environments.** ✅ 2026-08-20. git repo + submodules (slime @41014d1, robocasa @921c9a5, both = upstream main) + robosuite clone; `codemimic/` package + pyproject (dep groups sim/prep/train-client) + `scripts/setup_sim_env.sh`; sim uv env at `envs/sim` (py3.11, mujoco 3.3.1, numpy 2.2.5, robocasa installed --no-deps to skip lerobot/tianshou pins); kitchen assets downloaded (~15.5 GB, textures+generative+fixtures+objects); `slimerl/slime:latest` pulled (sglang 0.5.15.post1, ray 2.56.1, torch 2.11.0+cu129 — slime itself will be `pip install -e third_party/slime` at container launch); Qwen3.5-35B-A3B (67 GB, 14 shards) at `/scratch/cgao304/dev/agentic/coda/models/`. *Verified*: EGL headless render OK; CloseDrawer env created headless, reset + 10 steps + 3×256×256 camera obs OK.
- [x] **M1 — Data prep + replay verification.** ✅ 2026-08-20. `codemimic/data/{v3_reader,download_extras,build_index,build_bundles}.py` + `codemimic/sim/{action_order,episode_store,reset}.py` + `codemimic/eval/replay_check.py`. Extras streamed from Box tars (extras-only extraction, 1.6 GB) for all 65 tasks; `index.parquet` joins **7356/7356** episodes; **7356 bundles** built (1.2 GB: GT actions both orderings, 6 agentview + 1 wrist prompt frames). Replay sweep (2 eps × 65 tasks, 6 GPU shards): **final_state_success 92.3%, replay_success 90.0%**; resets 4–12 s, replay ~30 Hz. The 6 final-state-check failures (CloseBlenderLid, PickPlaceCounterToBlender, StartCoffeeMachine, TurnOffMicrowave, TurnOnBlender, TurnOnMicrowave) are the known stateful-fixture cases — their Python-side fixture state only advances through `env.step`, so the static state-jump check can't flip them; success still fires during real stepped execution, so RL reward remains sound (reward server will rely on success-during-execution for these).
- [x] **M2 — Sim reward service.** ✅ 2026-08-20. `codemimic/sim/{obs_api,executor,reward,worker,server,client}.py` + `codemimic/eval/{service_check,throughput_check}.py`. FastAPI service on 127.0.0.1:8100; spawn-based worker pool with episode-affinity routing (same episode → same worker → one scene load, then ms-level state resets); EGL rendering spread across GPUs; workers respawn on death / after N evals. Hand-written reference policies **descoped** (user decision — too hard under proprio+image-only obs); replaced by probe suite: GT-replay-as-code (validates the full code→sim→reward path, reward ≈ 1.0), zero policy (0.02–0.05), garbage/raiser/hang (0.0, server survives) — `service_check: PASS`. **Bug found & fixed**: cached-scene fast path leaked Python-side fixture state across evaluations (e.g. `Microwave._turned_on` stayed on → free success for any policy); now snapshot/restore pristine fixture state around every fast-path reset. Throughput: 32 worst-case evals (full step budget + rendering) in 153 s on 8 workers ⇒ ~38 s/eval/worker; ~0.85 evals/s extrapolated at 32 workers (256-eval GRPO batch ≈ 5 min; real policies cheaper).
- [x] **M3 — Offline eval of frozen model (go/no-go).** ✅ 2026-08-20. Test model switched to **Qwen3-VL-8B-Instruct** (user decision; 8B VL — vision needed for the frame prompts; slime can't train it natively but M3 is inference-only). `codemimic/rl/prompts.py` (system prompt documents the obs/action contract; user turn = instruction + 6 agentview frames + wrist frame) + `codemimic/eval/offline_eval.py`; sglang served in the slime container on GPU 7 (`codemimic-sglang`, :30000; note: sglang rejects n>1 with images → k parallel n=1 requests, prefix-cached). Executor now allows whitelisted imports (numpy/math/cv2) since models write `import numpy` regardless of instructions. **Results** (10 eps × k=4, 5 tasks, 192 s): parsed 100%, exec_ok 67.5%, reward mean 0.024 / max 0.092, success 0%, within-group reward std > 0.01 for **100%** of groups → **GO** (dense-signal criteria met), with the caveat that success=0% makes SFT cold-start likely valuable after M4 wiring.
- [x] **M4 — slime GRPO end-to-end (5-task subset).** ✅ 2026-08-21. Model switched to **Qwen3-VL-8B** (user decision) — required porting native training support to slime, done entirely outside the submodule in `codemimic/slime_ext/qwen3_vl.py` (HF→Megatron loader, model provider with deepstack injection + interleaved MRoPE, vocab-unpad patch for TP>1). Single-turn rollouts via slime's default multimodal path + `codemimic/rl/reward_rm.py` as `--custom-rm-path` (simpler than a custom generate fn); dataset via `codemimic/rl/build_dataset.py`; zero-variance group filter; CPU contract test passing. 20-rollout smoke run (8 eps × 4 samples, TP=2/DP=4, ~2 h): train-vs-rollout logprob diff ≈ 0.010 throughout (port correctness), **held-out eval reward 0.0246 → 0.0372 (+51%)**, truncation → 0; rollout 274 s vs train 8 s per cycle. Fixes en route: transformers pin (sglang qwen3_asr collision), docker `--ulimit nofile=1M` (raylet death), `--ref-load` workaround, OOM (TP2 + dynamic batch + ViT ckpting + expandable_segments). See BUILD.md for the full engineering record.
- [ ] **M5 — Scale + phase 2.** All 65 tasks with curriculum by M3 baseline reward; multi-turn revise loop (geo3k `BaseInteractionEnv` contract); full eval suite.

*(Each milestone: implement → verify → check the box with a short progress note → stop for review.)*

## Repo layout

See BUILD.md for the authoritative, up-to-date layout and run commands.

```
codemimic/
├── episode_store.py  unified per-episode store loader (single runtime source of truth)
├── data/      v3_reader.py · download_extras.py · build_store.py · frame_decode.py
├── sim/       action_order.py · reset.py · obs_api.py ·
│              executor.py · reward.py · worker.py · server.py · client.py
├── rl/        prompts.py · build_dataset.py · reward_rm.py · config.yaml · run_codemimic_grpo.sh
├── slime_ext/ qwen3_vl.py (native Qwen3-VL training support for slime)
└── eval/      replay_check.py · service_check.py · throughput_check.py · offline_eval.py
tests/         test_reward_rm.py
third_party/   slime/ (submodule) · robocasa/ (submodule) · robosuite/ (cloned)
artifacts/     generated data (index, bundles, extras, rl_data, eval results)
outputs/       run logs
```


