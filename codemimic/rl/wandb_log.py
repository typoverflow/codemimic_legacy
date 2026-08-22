"""Custom slime rollout/eval logging: aggregate CodeMimic sim statistics to wandb.

Wire with (both hooks return False so slime's default rollout/eval/perf
logging still runs — these only ADD `*/sim/*` metrics):
    --custom-rollout-log-function-path codemimic.rl.wandb_log.log_rollout
    --custom-eval-rollout-log-function-path codemimic.rl.wandb_log.log_eval

Source data is sample.metadata["sim"], stashed by codemimic.rl.reward_rm for every
sample. Metric namespaces bind to slime's step metrics (rollout/* -> rollout/
step, eval/* -> eval/step), so each log call includes its step key.

What is logged and why:
    reward mean/max        raw learning signal (max shows best-of-group headroom)
    exec_ok / success      the two M3 go/no-go curves: does the code run at all,
                           and does it EVER solve the task (reward can rise on
                           action similarity alone while success stays 0)
    action_sim/final_state remaining reward components — which term drives reward
    no_code / sim_error    format failures vs sim-service failures (infra alarm)
    terminated_by fracs    terminate() firing vs budget-exhaust vs exception vs
                           timeout — is the model learning to stop on its own
    steps_executed mean    do-nothing / instant-terminate detection
    divergence_step mean   how long generated actions track GT before drifting
    eval_wall_s mean/max   per-sample sim cost (rollout is ~95% of cycle time)
"""

from __future__ import annotations

import numpy as np


def _sim_stats(samples) -> dict[str, float]:
    sims = [
        s.metadata["sim"]
        for s in samples
        if isinstance(getattr(s, "metadata", None), dict) and isinstance(s.metadata.get("sim"), dict)
    ]
    if not sims:
        return {}
    comps = [m.get("components") or {} for m in sims]
    rewards = [m.get("reward") or 0.0 for m in sims]
    term = [m.get("terminated_by") for m in sims]
    div = [m["divergence_step"] for m in sims if m.get("divergence_step") is not None]
    wall = [m.get("wall_s") or 0.0 for m in sims]

    stats = {
        "sim/reward_mean": float(np.mean(rewards)),
        "sim/reward_max": float(np.max(rewards)),
        "sim/exec_ok": float(np.mean([c.get("exec_ok") or 0.0 for c in comps])),
        "sim/success": float(np.mean([c.get("success") or 0.0 for c in comps])),
        "sim/action_sim": float(np.mean([c.get("action_sim") or 0.0 for c in comps])),
        "sim/final_state": float(np.mean([c.get("final_state") or 0.0 for c in comps])),
        "sim/no_code_frac": float(np.mean([m.get("error") == "no code block" for m in sims])),
        "sim/sim_error_frac": float(np.mean([str(m.get("error") or "").startswith("sim service error") for m in sims])),
        "sim/terminate_frac": float(np.mean([t == "terminate" for t in term])),
        "sim/budget_frac": float(np.mean([t == "budget" for t in term])),
        "sim/exception_frac": float(np.mean([t == "exception" for t in term])),
        "sim/timeout_frac": float(np.mean([t == "timeout" for t in term])),
        "sim/steps_executed_mean": float(np.mean([m.get("steps_executed") or 0 for m in sims])),
        "sim/eval_wall_s_mean": float(np.mean(wall)),
        "sim/eval_wall_s_max": float(np.max(wall)),
    }
    if div:
        stats["sim/divergence_step_mean"] = float(np.mean(div))
    return stats


def log_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    from slime.utils import logging_utils
    from slime.utils.metric_utils import compute_rollout_step, dict_add_prefix

    stats = _sim_stats(samples)
    if stats:
        log_dict = dict_add_prefix(stats, "rollout/")
        log_dict["rollout/step"] = compute_rollout_step(args, rollout_id)
        logging_utils.log(args, log_dict, step_key="rollout/step")
    return False  # slime's default rollout/perf logging still runs


def log_eval(rollout_id, args, data, extra_metrics=None) -> bool:
    from slime.utils import logging_utils
    from slime.utils.metric_utils import compute_rollout_step, dict_add_prefix

    log_dict = {}
    for key in data:
        samples = data[key].get("samples") if isinstance(data[key], dict) else None
        if samples:
            log_dict |= dict_add_prefix(_sim_stats(samples), f"eval/{key}/")
    if log_dict:
        log_dict["eval/step"] = compute_rollout_step(args, rollout_id)
        logging_utils.log(args, log_dict, step_key="eval/step")
    return False  # slime's default eval logging still runs
