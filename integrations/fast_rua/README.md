# CodeMimic mode in Fast-RUA

Use Fast-RUA's existing LIBERO launcher for both benchmark episodes and replay-verified Panda demonstrations. This integration runs independently of the RoboCasa training entry point in this repository. It targets [Fast-RUA e69330b](https://github.com/roboterax/Fast-RUA/tree/e69330b628375ea5730c02f2395afef6130f0f5c).

## Prepare a checkout

From the CodeMimic root, give the helper a **new** directory. It fetches the pinned commit, applies [the changes to existing files](hooks.patch), and copies [the new modules and tests](overlay/) into the checkout. To use a local mirror or SSH, set `FAST_RUA_URL` to its Git URL.

```bash
bash integrations/fast_rua/prepare.sh ../fast-rua-codemimic
cd ../fast-rua-codemimic
```

Follow Fast-RUA's installation instructions in the prepared checkout. Build a demonstration cache as described in the [LIBERO guide](overlay/rl/libero_mimic.md). Bring your own original HDF5 releases and split selections. The helper downloads code only.

## Train

After starting Fast-RUA's usual Ray and SAM3 services, set its normal model, cluster and work directory variables. Use a new run directory. From the prepared checkout run

```bash
LIBERO_MODE=codemimic MIMIC_DIR=/data/mimic/train \
  bash rl/scripts/run_rl_libero.sh
```

The default sampler visits each task once per shuffled round and cycles through that task's demonstrations. GRPO siblings share the same reset and reference. The default score is 75% binary success plus 25% motion coverage. The group filter uses the mixed score and the progress panel reports binary success separately. Use `TASK_SAMPLING=demo` to shuffle demonstrations directly. With no demo settings the launcher uses the ordinary benchmark. See the guide for ablations and split handling.

## Maintain the integration

Edit the prepared checkout and test there. The overlay contains only new paths. Existing upstream files are represented by a unified diff against the pin. To refresh from an otherwise clean prepared checkout, copy changed overlay files back to their matching paths and regenerate the diff with `git diff --diff-filter=M HEAD`. Keep unrelated files, datasets, logs and credentials out of the integration. Verify changes in a fresh checkout before publishing.

```bash
PYTHONPATH=src:harness/src python -m pytest -q tests/test_libero_mimic.py
```
