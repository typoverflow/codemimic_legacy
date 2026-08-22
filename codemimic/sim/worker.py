"""Sim worker process: owns robocasa envs, evaluates generated code jobs.

Each worker is a spawned process. EGL device selection happens via env vars set
BEFORE mujoco is imported. Envs are cached per env_name; an exact reset_to
(scene reload, 5-20 s) happens only when the target episode changes — repeated
evaluations of the same episode (a GRPO group) reuse the loaded scene and jump
to the initial state in milliseconds.

Job:    {"episode_uid": str, "code": str, "max_steps_factor": float = 1.25,
         "call_timeout_s": float = 2.0, "total_timeout_s": float = 300.0}
Result: {"reward", "components", "divergence_step", "steps_executed",
         "terminated_by", "error", "traceback", "wall_s", "timings"}
"""

from __future__ import annotations

import collections
import os
import time
import traceback


def worker_main(conn, worker_id: int, num_gpus: int, episodes_root: str, reward_cfg: dict) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    if num_gpus > 0:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(worker_id % num_gpus)

    import numpy as np  # noqa: PLC0415

    from codemimic import episode_store  # noqa: PLC0415
    from codemimic.sim import reset as R  # noqa: PLC0415
    from codemimic.sim.executor import run_policy_code  # noqa: PLC0415
    from codemimic.sim.reward import RewardConfig, compute_reward  # noqa: PLC0415

    cfg = RewardConfig(**reward_cfg)
    envs: collections.OrderedDict[str, object] = collections.OrderedDict()  # env_name -> env
    loaded_uid: dict[str, str] = {}  # env_name -> episode_uid currently loaded
    fixture_snaps: dict[str, dict] = {}  # env_name -> pristine fixture python state

    def get_env(bundle):
        env = envs.get(bundle.env_name)
        if env is None:
            while len(envs) >= 2:  # keep footprint bounded
                _, old = envs.popitem(last=False)
                loaded_uid.pop(getattr(old, "_codemimic_env_name", ""), None)
                old.close()
            env = R.create_env_for_bundle(bundle, use_camera_obs=True, camera_size=256)
            env._codemimic_env_name = bundle.env_name
            envs[bundle.env_name] = env
        envs.move_to_end(bundle.env_name)
        return env

    def evaluate(job: dict) -> dict:
        t0 = time.time()
        bundle = episode_store.load_episode(job["episode_uid"], episodes_root)
        env = get_env(bundle)
        t_env = time.time()
        if loaded_uid.get(bundle.env_name) != bundle.episode_uid:
            R.reset_to(env, bundle)
            loaded_uid[bundle.env_name] = bundle.episode_uid
            fixture_snaps[bundle.env_name] = R.snapshot_fixture_state(env)
        else:
            # Python-side fixture state (microwave on/off, timers, ...) is not
            # part of the mujoco state vector — restore the pristine snapshot.
            R.restore_fixture_state(env, fixture_snaps[bundle.env_name])
            R.set_state(env, bundle.initial_state)
        t_reset = time.time()

        max_steps = int(job.get("max_steps_factor", 1.25) * len(bundle.gt_actions_env))
        res = run_policy_code(
            job["code"], env, max_steps=max_steps,
            call_timeout_s=job.get("call_timeout_s", 2.0),
            total_timeout_s=job.get("total_timeout_s", 300.0),
        )
        scored = compute_reward(res, bundle, nq=env.sim.model.nq, cfg=cfg)

        div_step = None
        if res.steps_executed and len(bundle.gt_actions_lerobot):
            n = min(res.steps_executed, len(bundle.gt_actions_lerobot))
            d = np.linalg.norm(res.actions_lerobot[:n] - bundle.gt_actions_lerobot[:n], axis=1)
            over = np.nonzero(d > 0.5)[0]
            div_step = int(over[0]) if len(over) else None

        return dict(
            episode_uid=bundle.episode_uid,
            reward=scored["reward"],
            components=scored["components"],
            divergence_step=div_step,
            steps_executed=res.steps_executed,
            terminated_by=res.terminated_by,
            error=res.error,
            traceback=res.traceback,
            wall_s=round(res.wall_s, 2),
            timings=dict(env_s=round(t_env - t0, 2), reset_s=round(t_reset - t_env, 2)),
            worker_id=worker_id,
        )

    conn.send({"status": "ready", "worker_id": worker_id})
    while True:
        try:
            job = conn.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if job is None:
            break
        try:
            conn.send({"status": "ok", **evaluate(job)})
        except Exception as e:  # noqa: BLE001 — worker must survive bad jobs
            conn.send({
                "status": "error",
                "episode_uid": job.get("episode_uid"),
                "reward": 0.0,
                "components": dict(action_sim=0.0, final_state=0.0, success=0.0, exec_ok=0.0),
                "error": f"worker evaluate() failed: {e!r}",
                "traceback": traceback.format_exc(limit=8),
                "worker_id": worker_id,
            })
    for env in envs.values():
        env.close()
