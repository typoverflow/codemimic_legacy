"""Decode frames from an episode's per-episode video clips (prep env, pyav).

The prompt pipeline samples k agentview frames + the first wrist frame at
build time instead of materializing them in the store (the store keeps only
first/last stills + the full clips).
"""

from __future__ import annotations

import os

import numpy as np


def decode_frames(episode_dir: str, camera: str, rel_timestamps: list[float]) -> list[np.ndarray]:
    """Frames at the given timestamps (seconds from episode start), HWC uint8 RGB.

    Same selection rule as the original v3 reader: nearest decoded frame at or
    after the target (clamped to the clip's duration). One sequential decode
    pass — per-episode clips are short, seeking isn't worth it.
    """
    import av

    path = os.path.join(episode_dir, "videos", f"{camera}.mp4")
    decoded: list[tuple[float, np.ndarray]] = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            decoded.append((frame.time or 0.0, frame.to_ndarray(format="rgb24")))
    if not decoded:
        raise ValueError(f"no frames decoded from {path}")

    end = decoded[-1][0]
    out = []
    for t in rel_timestamps:
        target = min(max(t, 0.0), end)
        img = next((im for ft, im in decoded if ft >= target - 1e-6), decoded[-1][1])
        out.append(img)
    return out


def prompt_frames(episode_dir: str, length: int, fps: float, k: int = 6) -> tuple[list[np.ndarray], list[str]]:
    """The k agentview_left frames spanning the demo + the t=0 wrist frame.

    Returns (images, names) in prompt order; names match the historical bundle
    convention (agentview_left_00.jpg ... eye_in_hand_00.jpg).
    """
    duration = length / fps
    ts = [duration * i / max(k - 1, 1) for i in range(k)]
    images = decode_frames(episode_dir, "agentview_left", ts)
    names = [f"agentview_left_{i:02d}.jpg" for i in range(k)]
    images += decode_frames(episode_dir, "eye_in_hand", [0.0])
    names.append("eye_in_hand_00.jpg")
    return images, names
