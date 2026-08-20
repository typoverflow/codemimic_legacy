"""Reward computation from a RolloutResult vs the episode's ground truth.

r = w_success * success
  + w_final   * exp(-beta * mean qpos error vs GT final state)
  + w_action  * mean_t exp(-alpha * ||a_t - a^gt_t||^2)   (gated on coverage)
  - penalties (bad format / exception)

success = success observed at ANY executed step or at the end (stateful
fixtures such as microwaves/blenders only update through env.step, so
success-during-execution is the reliable signal).
GT final state is the demo's recorded states[-1] — never a replay product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    w_success: float = 0.5
    w_final: float = 0.3
    w_action: float = 0.2
    alpha: float = 2.0            # action-similarity sharpness (per-step squared L2)
    beta: float = 50.0            # final-state sharpness (mean squared qpos error)
    min_coverage: float = 0.5     # action credit requires steps >= 0.5 * T_gt
    exception_penalty: float = 0.05
    format_penalty: float = 0.0   # reward when no valid policy code at all


def qpos_slice(state: np.ndarray, nq: int) -> np.ndarray:
    """Flattened mujoco state layout: [time(1), qpos(nq), qvel(nv), ...]."""
    return state[1 : 1 + nq]


def compute_reward(res, bundle, nq: int, cfg: RewardConfig | None = None) -> dict:
    cfg = cfg or RewardConfig()
    gt = bundle.gt_actions_lerobot
    t_gt = len(gt)

    if res.actions_lerobot is None or (res.steps_executed == 0 and not res.exec_ok):
        return dict(
            reward=cfg.format_penalty,
            components=dict(action_sim=0.0, final_state=0.0, success=0.0, exec_ok=0.0),
        )

    # action similarity over the overlapping prefix
    n = min(res.steps_executed, t_gt)
    if n > 0:
        d2 = np.sum((res.actions_lerobot[:n] - gt[:n]) ** 2, axis=1)
        action_sim = float(np.mean(np.exp(-cfg.alpha * d2)))
    else:
        action_sim = 0.0
    if res.steps_executed < cfg.min_coverage * t_gt:
        action_sim = 0.0  # anti "do-nothing + terminate" farming

    # final-state similarity on qpos only (velocities are noise)
    q_final = qpos_slice(res.final_sim_state, nq)
    q_gt = qpos_slice(bundle.final_state, nq)
    final_state = float(np.exp(-cfg.beta * np.mean((q_final - q_gt) ** 2)))

    success = 1.0 if res.success_any else 0.0

    reward = cfg.w_success * success + cfg.w_final * final_state + cfg.w_action * action_sim
    if not res.exec_ok:
        reward = max(0.0, reward - cfg.exception_penalty)

    return dict(
        reward=float(reward),
        components=dict(
            action_sim=round(action_sim, 4),
            final_state=round(final_state, 4),
            success=success,
            exec_ok=1.0 if res.exec_ok else 0.0,
        ),
    )
