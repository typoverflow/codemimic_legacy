"""Prompt construction for the coding agent.

The VLM sees k agentview frames spanning the demo + the first wrist frame,
the language instruction, and the exact obs/action API documentation. It must
answer with ONE python code block defining policy(obs) and terminate(obs).
"""

from __future__ import annotations

import base64
import json
import os

SYSTEM_PROMPT = """You are an expert robotics engineer. You write closed-loop Python control \
programs that reproduce demonstrated robot behaviors in a kitchen simulator.

The robot is a PandaOmron mobile manipulator: a 7-DoF Franka arm with a parallel gripper \
on a holonomic mobile base with a torso lift. Control runs at 20 Hz.

## Program contract
Write ONE python code block defining exactly:

    def policy(obs) -> action     # numpy array, shape (12,), values in [-1, 1]
    def terminate(obs) -> bool    # True when the task is finished

Available globals: `np` (numpy), `cv2` (OpenCV), `math`. No imports allowed, no file/network I/O. \
You may define helper functions, classes, and module-level state (e.g. counters, phase machines).

## Observation `obs` (dict)
- obs["t"]: int — control step index, starts at 0.
- obs["proprio"]: dict of float64 numpy arrays:
    - "base_pos" (3,): world base position [x, y, z]
    - "base_quat" (4,): world base orientation quaternion [x, y, z, w]
    - "eef_pos_rel" (3,): end-effector position relative to the base frame
    - "eef_quat_rel" (4,): end-effector orientation relative to the base frame
    - "gripper_qpos" (2,): gripper finger joint positions (~0.04 open ... ~0.0 closed each)
- obs["images"]: dict of uint8 RGB arrays (256, 256, 3), upright:
    - "agentview_left", "agentview_right": cameras on the mobile base looking at the scene
    - "eye_in_hand": wrist camera

## Action (numpy array, shape (12,), each dim in [-1, 1])
- action[0:4]: base motion [forward/back, left/right strafe, rotation, torso up/down] (velocities)
- action[4]: control mode: -1.0 = ARM active (base frozen), +1.0 = BASE active (arm frozen). \
Use exactly -1.0 or +1.0.
- action[5:8]: end-effector delta position [dx, dy, dz] in the base frame (applies when mode = -1)
- action[8:11]: end-effector delta rotation (axis-angle, applies when mode = -1)
- action[11]: gripper: +1.0 = close, -1.0 = open

## Strategy advice
- Study the demonstration frames to understand the motion phases, then implement a phase \
machine driven by proprioception (and step count), verifying progress visually where helpful.
- Move deliberately; small per-step deltas (|value| ≲ 0.3) track better than saturated commands.
- terminate(obs) should fire once the demonstrated outcome is reached (typically near the \
demo's duration; do not run forever)."""

USER_TEMPLATE = """## Task
{instruction}

## Demonstration
The demo lasts {length} steps ({seconds:.1f} s at 20 Hz). Below are {n_frames} agentview_left \
frames sampled uniformly across it, in temporal order, followed by the wrist camera view at t=0.

{frame_tokens}

Write the python code block implementing policy(obs) and terminate(obs) so that executing it \
from the demo's initial state reproduces this demonstration."""


K_AGENTVIEW_FRAMES = 6


def image_to_data_uri(img) -> str:
    """HWC uint8 RGB array -> jpeg data URI."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(episode_dir: str) -> list[dict]:
    """OpenAI chat-completions style messages with interleaved images.

    Frames are decoded from the episode's per-episode video clips (prep env)."""
    from codemimic.data.frame_decode import prompt_frames

    with open(os.path.join(episode_dir, "episode.json")) as f:
        meta = json.load(f)
    images, _ = prompt_frames(episode_dir, meta["length"], meta["fps"], k=K_AGENTVIEW_FRAMES)

    text = USER_TEMPLATE.format(
        instruction=meta["instruction"],
        length=meta["length"],
        seconds=meta["length"] / meta["fps"],
        n_frames=K_AGENTVIEW_FRAMES,
        frame_tokens="",
    ).strip()

    content: list[dict] = [{"type": "text", "text": text}]
    content += [
        {"type": "image_url", "image_url": {"url": image_to_data_uri(img)}} for img in images
    ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def extract_code(response_text: str) -> str | None:
    """Last ```python fenced block, else last fenced block, else None."""
    import re

    blocks = re.findall(r"```(?:python)?\n(.*?)```", response_text, flags=re.DOTALL)
    return blocks[-1].strip() if blocks else None
