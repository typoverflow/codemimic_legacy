"""Env construction + exact reset-to-demo-state for RoboCasa episodes.

The reset recipe mirrors
third_party/robocasa/robocasa/scripts/dataset_scripts/playback_dataset.py:165
(set_ep_meta -> hard reset -> edit_model_xml -> reset_from_xml_string ->
set_state_from_flattened -> forward). ep_meta alone re-samples object poses,
so the recorded model.xml AND states[0] are both required for exactness.
"""

from __future__ import annotations

import numpy as np

CAMERA_NAMES = [
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
]


def create_env_for_bundle(bundle, use_camera_obs: bool = True, camera_size: int = 256):
    """Build the env from the dataset's own env_kwargs (guarantees identical
    controller config / layout constraints as the recording)."""
    import robocasa  # noqa: F401, PLC0415 — importing registers the kitchen envs
    import robosuite  # noqa: PLC0415 — heavy import, sim env only

    env_kwargs = dict(bundle.env_kwargs)
    env_kwargs["env_name"] = bundle.env_name
    env_kwargs.update(
        has_renderer=False,
        has_offscreen_renderer=use_camera_obs,
        use_camera_obs=use_camera_obs,
        ignore_done=True,
        control_freq=20,
    )
    if use_camera_obs:
        env_kwargs.update(
            camera_names=CAMERA_NAMES,
            camera_heights=camera_size,
            camera_widths=camera_size,
        )
    return robosuite.make(**env_kwargs)


def reset_to(env, bundle, state: np.ndarray | None = None) -> None:
    """Hard-reset `env` to the bundle's scene and the given flattened mujoco
    state (default: the episode's initial state)."""
    env.set_ep_meta(bundle.ep_meta)
    env.reset()
    xml = env.edit_model_xml(bundle.model_xml)
    env.reset_from_xml_string(xml)
    env.sim.reset()
    env.sim.set_state_from_flattened(state if state is not None else bundle.initial_state)
    env.sim.forward()
    env.update_state()


def set_state(env, state: np.ndarray) -> None:
    """Fast path: jump the already-loaded scene to a flattened mujoco state."""
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    env.update_state()


def snapshot_fixture_state(env) -> dict:
    """Capture Python-side fixture state (e.g. Microwave._turned_on, timers,
    temperature flags) that lives OUTSIDE the mujoco state vector.

    set_state() alone cannot restore these, so the worker snapshots them right
    after a pristine reset_to() and restores them before every fast-path reuse
    of the loaded scene. Only scalar attributes are tracked — sufficient for
    robocasa's stateful fixtures, whose mutable state is bools/floats/strs.
    """
    snap = {}
    for name, fxtr in getattr(env, "fixtures", {}).items():
        snap[name] = {
            k: v
            for k, v in vars(fxtr).items()
            if isinstance(v, (bool, int, float, str, type(None), np.bool_, np.integer, np.floating))
        }
    return snap


def restore_fixture_state(env, snap: dict) -> None:
    for name, attrs in snap.items():
        fxtr = env.fixtures.get(name)
        if fxtr is not None:
            vars(fxtr).update(attrs)
