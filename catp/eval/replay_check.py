"""M1 verification: reset-to-demo + GT action replay fidelity (sim env).

For sampled episodes:
  (a) success-on-final-GT-state — jump the sim to the recorded final state and
      expect _check_success() == True (validates reset + success predicates);
  (b) GT action replay — from the initial state, step the recorded actions and
      measure state divergence + end success (diagnostic only; the RL reward
      never depends on replay determinism).

Usage:
    MUJOCO_GL=egl envs/sim/bin/python -m catp.eval.replay_check --per-task 2 [--tasks CloseDrawer,...]
"""

from __future__ import annotations

import argparse
import collections
import json
import time
import traceback

import numpy as np

from catp.sim import episode_store, reset as R


def check_episode(env, bundle) -> dict:
    out = dict(uid=bundle.episode_uid, task=bundle.task, T=len(bundle.gt_actions_env))

    t0 = time.time()
    R.reset_to(env, bundle)
    out["reset_s"] = round(time.time() - t0, 2)

    # (a) success on the recorded final state
    R.set_state(env, bundle.final_state)
    out["final_state_success"] = bool(env._check_success())

    # (b) action replay from the initial state
    R.set_state(env, bundle.initial_state)
    div_step, max_div = None, 0.0
    t0 = time.time()
    for t, action in enumerate(bundle.gt_actions_env):
        env.step(action)
        if t + 1 < len(bundle.states):
            err = float(np.max(np.abs(env.sim.get_state().flatten() - bundle.states[t + 1])))
            max_div = max(max_div, err)
            if div_step is None and err > 0.01:
                div_step = t
    out["replay_hz"] = round(len(bundle.gt_actions_env) / (time.time() - t0), 1)
    out["replay_success"] = bool(env._check_success())
    out["first_div_step"] = div_step
    out["max_div"] = round(max_div, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--tasks", default=None, help="comma-separated task filter")
    ap.add_argument("--use-camera-obs", action="store_true", help="also render cameras during replay")
    ap.add_argument("--out", default="/scratch/cgao304/dev/agentic/catp/artifacts/replay_check.jsonl")
    ap.add_argument("--shard", default=None, help="i/n: process only the i-th of n task shards")
    args = ap.parse_args()
    if args.shard:
        shard_i, shard_n = map(int, args.shard.split("/"))
        args.out = f"{args.out}.shard{shard_i}"

    by_task: dict[str, list[str]] = collections.defaultdict(list)
    for uid in episode_store.list_uids():
        by_task[uid_task(uid)].append(uid)

    task_filter = set(args.tasks.split(",")) if args.tasks else None
    results, failures = [], []
    with open(args.out, "w") as fout:
        for k, task in enumerate(sorted(by_task)):
            if task_filter and task not in task_filter:
                continue
            if args.shard and k % shard_n != shard_i:
                continue
            env = None
            for uid in by_task[task][: args.per_task]:
                bundle = episode_store.load_bundle(uid)
                try:
                    if env is None:
                        env = R.create_env_for_bundle(bundle, use_camera_obs=args.use_camera_obs)
                    r = check_episode(env, bundle)
                    results.append(r)
                    fout.write(json.dumps(r) + "\n")
                    fout.flush()
                    print(r, flush=True)
                except Exception as e:  # noqa: BLE001
                    failures.append((uid, str(e)))
                    print(f"FAILED {uid}: {e}", flush=True)
                    traceback.print_exc()
            if env is not None:
                env.close()

    n = len(results)
    if n:
        fss = np.mean([r["final_state_success"] for r in results])
        rps = np.mean([r["replay_success"] for r in results])
        print(f"\n=== {n} episodes | final_state_success {fss:.1%} | replay_success {rps:.1%} "
              f"| failures {len(failures)} ===")


def uid_task(uid: str) -> str:
    import os
    d = episode_store._uid_to_dir(episode_store.DEFAULT_BUNDLES_ROOT)[uid]
    return os.path.basename(os.path.dirname(d))


if __name__ == "__main__":
    main()
