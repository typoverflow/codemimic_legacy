"""Action/state ordering conversions between the LeRobot datasets and the robosuite env.

Pure numpy so it can be imported from any environment (prep, sim, train).

Layouts (authoritative sources:
  third_party/robocasa/robocasa/models/assets/groot_dataset_assets/PandaOmron_modality.json
  third_party/robocasa/robocasa/utils/lerobot_utils.py ACTION_KEY_ORDERING_HDF5):

LeRobot action (12):  base_motion[0:4], control_mode[4:5],
                      end_effector_position[5:8], end_effector_rotation[8:11],
                      gripper_close[11:12]
Env/robosuite action: end_effector_position[0:3], end_effector_rotation[3:6],
                      gripper_close[6:7], base_motion[7:11], control_mode[11:12]

LeRobot state (16):   base_position[0:3], base_rotation[3:7],
                      end_effector_position_relative[7:10],
                      end_effector_rotation_relative[10:14], gripper_qpos[14:16]

control_mode convention: -1 = arm active, +1 = base active.
"""

from __future__ import annotations

import numpy as np

# index of each env-ordered slot in the lerobot-ordered vector
_LEROBOT_TO_ENV = np.array([5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4])
_ENV_TO_LEROBOT = np.argsort(_LEROBOT_TO_ENV)

STATE_KEYS = {
    "base_pos": (0, 3),
    "base_quat": (3, 7),
    "eef_pos_rel": (7, 10),
    "eef_quat_rel": (10, 14),
    "gripper_qpos": (14, 16),
}


def lerobot_to_env(action: np.ndarray) -> np.ndarray:
    """(…, 12) lerobot-ordered action(s) -> env/robosuite ordering."""
    action = np.asarray(action)
    assert action.shape[-1] == 12, f"expected 12-dim action, got {action.shape}"
    return action[..., _LEROBOT_TO_ENV]


def env_to_lerobot(action: np.ndarray) -> np.ndarray:
    """(…, 12) env/robosuite-ordered action(s) -> lerobot ordering."""
    action = np.asarray(action)
    assert action.shape[-1] == 12, f"expected 12-dim action, got {action.shape}"
    return action[..., _ENV_TO_LEROBOT]


def split_state(state16: np.ndarray) -> dict[str, np.ndarray]:
    """16-dim lerobot state vector -> named proprio dict."""
    state16 = np.asarray(state16)
    assert state16.shape[-1] == 16, f"expected 16-dim state, got {state16.shape}"
    return {k: state16[..., a:b] for k, (a, b) in STATE_KEYS.items()}
