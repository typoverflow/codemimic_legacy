"""Read the local LeRobot-v3 mirror (robocasa365-pretrain-atomic) without lerobot.

Only needs pyarrow/pandas (+ pyav for video decode). The v3 layout:
  meta/info.json
  meta/episodes/chunk-XXX/file-XXX.parquet   # one row per episode
  meta/tasks.parquet                          # task string -> task_index
  data/chunk-XXX/file-XXX.parquet             # frames, many episodes per file
  videos/<video_key>/chunk-XXX/file-XXX.mp4   # many episodes per file, located by timestamps
"""

from __future__ import annotations

import glob
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

V3_ROOT = os.environ.get(
    "CodeMimic_V3_ROOT",
    "/data/cgao304/dev/agentic/coda/data/robocasa365-pretrain-atomic",
)

CAMERA_KEYS = [
    "observation.images.robot0_agentview_left",
    "observation.images.robot0_agentview_right",
    "observation.images.robot0_eye_in_hand",
]


def load_info(root: str = V3_ROOT) -> dict:
    with open(os.path.join(root, "meta", "info.json")) as f:
        return json.load(f)


@lru_cache(maxsize=4)
def load_episodes(root: str = V3_ROOT) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(root, "meta", "episodes", "**", "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.set_index("episode_index", drop=False).sort_index()


@lru_cache(maxsize=4)
def load_tasks(root: str = V3_ROOT) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))


def episode_row(episode_index: int, root: str = V3_ROOT) -> pd.Series:
    return load_episodes(root).loc[episode_index]


def episode_frames(episode_index: int, root: str = V3_ROOT) -> pd.DataFrame:
    """All frame rows (actions, states, timestamps) for one episode."""
    row = episode_row(episode_index, root)
    path = os.path.join(
        root,
        "data",
        f"chunk-{int(row['data/chunk_index']):03d}",
        f"file-{int(row['data/file_index']):03d}.parquet",
    )
    df = pd.read_parquet(path)
    df = df[df["episode_index"] == episode_index].sort_values("frame_index")
    return df.reset_index(drop=True)


def episode_actions(episode_index: int, root: str = V3_ROOT) -> np.ndarray:
    """(T, 12) float64 actions in LeRobot ordering [base4, mode1, eef_pos3, eef_aa3, grip1]."""
    frames = episode_frames(episode_index, root)
    return np.stack(frames["action"].to_numpy())


def episode_video_segment(episode_index: int, camera_key: str, root: str = V3_ROOT) -> tuple[str, float, float]:
    """(mp4_path, from_ts, to_ts) locating this episode inside the shared video file."""
    row = episode_row(episode_index, root)
    path = os.path.join(
        root,
        "videos",
        camera_key,
        f"chunk-{int(row[f'videos/{camera_key}/chunk_index']):03d}",
        f"file-{int(row[f'videos/{camera_key}/file_index']):03d}.mp4",
    )
    return path, float(row[f"videos/{camera_key}/from_timestamp"]), float(row[f"videos/{camera_key}/to_timestamp"])


def decode_frames(
    episode_index: int,
    camera_key: str,
    rel_timestamps: list[float],
    root: str = V3_ROOT,
) -> list[np.ndarray]:
    """Decode frames at the given timestamps (seconds, relative to episode start).

    Returns HWC uint8 RGB arrays, one per requested timestamp (nearest frame at
    or after the target). Requires pyav.
    """
    import av

    path, from_ts, to_ts = episode_video_segment(episode_index, camera_key, root)
    targets = sorted(set(min(from_ts + max(t, 0.0), max(to_ts - 1e-3, from_ts)) for t in rel_timestamps))
    out: dict[float, np.ndarray] = {}
    with av.open(path) as container:
        stream = container.streams.video[0]
        for target in targets:
            container.seek(int(target / float(stream.time_base)), stream=stream)
            for frame in container.decode(stream):
                if frame.time is None or frame.time >= target - 1e-6:
                    out[target] = frame.to_ndarray(format="rgb24")
                    break
    frames = []
    for t in rel_timestamps:
        target = min(from_ts + max(t, 0.0), max(to_ts - 1e-3, from_ts))
        # nearest decoded target
        key = min(out.keys(), key=lambda k: abs(k - target))
        frames.append(out[key])
    return frames
