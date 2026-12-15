# CodeMimic mode for LIBERO GRPO

Use this mode for Panda on LIBERO Spatial, Object, Goal, 10 and 90. It changes training resets and the scalar consumed by GRPO. Ordinary LIBERO training and the standard evaluation files keep the benchmark resets and binary reward. There is no runtime dependency on CodeMimic.

## Build a reference split

Start from the original LIBERO teleoperation HDF5 files with MuJoCo states, model XML and 7D actions. An image/action conversion alone cannot reconstruct the scene. Pin the dataset revision, simulator installation and repository commit in your experiment record. Use the same simulator installation for preparation and rollout.

Create a JSON list of the desired training demonstrations. Use a separate selection for held-out demonstrations. When comparing to CodeMimic, take the training UIDs from its manifest before replay verification. For example, `libero_goal_t00_d00` gives the first row here.

```json
[
  {"suite": "libero_goal", "task_id": 0, "demo_id": 0},
  {"suite": "libero_spatial", "task_id": 1, "demo_id": 0},
  {"suite": "libero_90", "task_id": 89, "demo_id": 0}
]
```

The four evaluation suites use task IDs 0–9. LIBERO-90 uses 0–89. Each task has 50 demonstration IDs (0–49). LIBERO-90 uses a 520-step training cap borrowed from LIBERO-10, since there is no corresponding PRO evaluation budget. Its tasks do not enter the PRO perturbation registry.

Run from the repository root with a fresh output directory and the same Mesa software rendering environment as the simulator. The builder uses one simulator at a time. A CPU node is sufficient.

```bash
source "$RUA_HARNESS_LIBERO_ENV"
mesa="$WORK_DIR/envs/mesa"
export LD_LIBRARY_PATH="$mesa/lib:$WORK_DIR/envs/rua-harness-host/lib:${LD_LIBRARY_PATH:-}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa/share/glvnd/egl_vendor.d/50_mesa.json"
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
PYTHONPATH=harness/src "$LIBERO_BENCH_PY" rl/scripts/build_libero_mimic.py \
  /data/LIBERO-datasets train-selection.json /data/mimic/train --split train --max-arm-rmse-rad 0.05
```

Use separate directories and mark held-out selections with `--split eval` or `--split unused`. Training rejects those labels. The builder trusts your selection file to assign the correct split. The 0.05 rad cutoff is an experimental choice.

The builder resolves each task by suite and task name in the native registry. It takes a single demonstration's initial time, qpos, qvel and fixed fixture poses from its HDF5 group. Fixture poses live in XML outside the flattened state. Only numerical poses and joint names are taken from XML. The recorded model itself is never executed. The controller and assets come from the target simulator.

* The demo index becomes the seed for this recorded reset. Its presence alongside a content digest distinguishes it from a benchmark trial. Benchmark trial 0 and demo 0 can have different objects and fixture poses. Demo scenes begin at the recorded state and skip the ordinary ten settling actions.
* Four LIBERO-90 living room tasks use a legacy salad dressing distractor. In the target asset the same geometry sits under a translated child body. The builder checks the transform and joint, adjusts the free joint position and linear velocity for the offset, and checks that the geometry returns to the recorded world position in both replays. Conversions are flagged in the audit. Keep newly recovered examples separate if the source split excluded them.
* At 20 Hz, remove near-zero arm actions with no gripper change using the OpenVLA convention. Stop at the first native success or the suite horizon. Ignore the release's stored reward labels.
* A successful replay must reproduce its full state trace and measured poses in a second fresh simulator. Failures and non-repeatable trajectories are excluded. Configuration and schema errors abort the build.
* Inspect `audit.jsonl`. Repeatability in this simulator does not establish agreement with the operator. Arm joint RMSE (rad) and finger gap RMSE (m) compare the replay with the recorded **pre-action** states at retained action indices. To exclude high-drift references, set `--max-arm-rmse-rad` explicitly. Calibrate it on the intended split. A threshold can change the task mix.
* Publish the completed directory to each rollout machine at the same path. It contains `build.json`, `selection.json`, `audit.jsonl`, `episodes.json` and a checksummed NPZ per accepted layout. Keep it read-only during training. Each row binds a single reference to its reset, including all GRPO siblings and retries. Missing, stale or mismatched references fail closed.

## Train

Use the normal Ray and SAM3 setup. In a clean training shell, add these settings to the existing LIBERO launcher. Use a new run directory for a new selection, weight or reward mode.

```bash
LIBERO_MODE=codemimic MIMIC_DIR=/data/mimic/train MIMIC_WEIGHT=0.25 \
  bash rl/scripts/run_rl_libero.sh
```

The proposed starting mix is `(1 - w) * success + w * coverage`. Set `w=0` for success only on the same demo resets. With no demo settings the launcher defaults to `LIBERO_MODE=benchmark`. Supplying `MIMIC_DIR` alone selects CodeMimic mode. The optional mode defaults to `w=0.25`, with a valid range of 0 to 1. Below 0.5 every success outranks every failure before GRPO normalization.

Coverage follows the fixed-base CodeMimic objective. Compare TCP position, relative rotation angle and finger gap using scales 0.08 m, 0.824 rad and 0.08 m. A fixed rigid change of frame or tool axes leaves these errors unchanged. Both trajectories use the target simulator's observations. With squared normalized distance `d`, agent step `i`, reference step `j` and reference length `L`, a match contributes `exp(-d/2 - max(0, i-j)/L)`. Maximize the mean over all nondecreasing assignments of reference frames to agent frames, fixing the reset to frame zero. The streaming dynamic program uses O(L) working memory and O(TL) time. A rollout with zero executed steps earns zero coverage. After a response budget cutoff, the latest executed prefix determines the reward. A simulator failure follows the normal failed-trajectory path.

Only trusted host processes see reference data. The policy receives observations and normal tool outputs. The episode record includes `policy_reward`, `success`, `coverage`, `hold_coverage`, `path_ratio` and `mimic_weight`. Holding a pose after taking an action can have positive coverage. Monitor the gap to the hold baseline and report task success separately.

### Task and group sampling

| Setting | Behavior |
| --- | --- |
| `TASK_SAMPLING=task` (default) | Each round shuffles the available (suite, task ID) pairs and draws one layout per task. Each task cycles through its verified demonstrations in shuffled order without replacement. |
| `TASK_SAMPLING=demo` | Use the existing shuffled dataset. Tasks with more demonstrations appear more often. |
| `algorithm.filter_groups.metric=policy_reward` (default in CodeMimic mode) | Keep complete groups with varying mixed scores. All-success or all-failure groups can contribute when their coverage varies. |
| `algorithm.filter_groups.metric=success` | Keep only groups with both outcomes. Only this setting supports `INITIAL_STATE_SAMPLING=true` in CodeMimic mode. |
| `algorithm.filter_groups.enable=false` | Disable variance filtering for a short smoke test. Tied scores then yield zero GRPO advantages. |

One epoch has as many draws as there are verified rows. A task round can cross an epoch boundary. Balancing applies before DAPO and rollout failures. Tasks are equally weighted across suites, so a larger suite still contributes more tasks. The sampler saves its cursor and verifies the seed and ordered references on resume. Pass `data.seed=123` as a trailing override to change the default seed of 42 for a fresh run. Benchmark validation never uses this sampler.

CodeMimic defaults to `INITIAL_STATE_SAMPLING=false` so all-success groups with different coverage still reach the variance filter. The progress panel tracks binary success separately. To reproduce the earlier demo-weighted, success-filtered setup use `TASK_SAMPLING=demo INITIAL_STATE_SAMPLING=true` and append `algorithm.filter_groups.metric=success`. GRPO standardization may amplify small coverage differences. Compare modes at fixed rollout budget.

## Checks

```bash
PYTHONPATH=src:harness/src python -m pytest -q tests/test_libero_mimic.py
```

For acceptance, check that two siblings share a reset and reference, the reference scores one against itself, failures can earn positive reward while retaining zero success, and held-out benchmark episodes have no demo key. Compare benchmark success, demo-reset success at zero weight and the same demo resets with nonzero weight. Report replay retention by task alongside success to expose selection bias.
