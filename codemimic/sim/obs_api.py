"""The observation dict handed to generated policy code.

Contract (user decision: proprio + images ONLY, no privileged object state):

    obs = {
        "t": int,                      # control step index (starts at 0)
        "proprio": {
            "base_pos":      (3,)  float64,  # world base position
            "base_quat":     (4,)  float64,  # world base orientation (xyzw)
            "eef_pos_rel":   (3,)  float64,  # end-effector pos relative to base
            "eef_quat_rel":  (4,)  float64,  # end-effector orientation relative to base
            "gripper_qpos":  (2,)  float64,  # gripper finger joint positions
        },
        "images": {
            "agentview_left":  (256,256,3) uint8 RGB, upright
            "agentview_right": (256,256,3) uint8 RGB, upright
            "eye_in_hand":     (256,256,3) uint8 RGB, upright
        },
    }

The proprio fields match the dataset's observation.state layout
(codemimic/sim/action_order.py STATE_KEYS) so demo statistics transfer directly.
Raw robosuite camera arrays are vertically flipped; we un-flip here.
"""

from __future__ import annotations

import numpy as np

PROPRIO_KEYS = {
    "base_pos": "robot0_base_pos",
    "base_quat": "robot0_base_quat",
    "eef_pos_rel": "robot0_base_to_eef_pos",
    "eef_quat_rel": "robot0_base_to_eef_quat",
    "gripper_qpos": "robot0_gripper_qpos",
}

IMAGE_KEYS = {
    "agentview_left": "robot0_agentview_left_image",
    "agentview_right": "robot0_agentview_right_image",
    "eye_in_hand": "robot0_eye_in_hand_image",
}


def make_obs(raw_obs: dict, t: int) -> dict:
    """Build the policy-facing obs dict from a robosuite observation dict."""
    return {
        "t": t,
        "proprio": {k: np.asarray(raw_obs[rk], dtype=np.float64).copy() for k, rk in PROPRIO_KEYS.items()},
        "images": {k: np.ascontiguousarray(raw_obs[rk][::-1]) for k, rk in IMAGE_KEYS.items()},
    }


def obs_from_env(env, t: int) -> dict:
    """Observation without stepping (after a reset/state-set)."""
    return make_obs(env._get_observations(force_update=True), t)
