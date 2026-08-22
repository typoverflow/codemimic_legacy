"""Load episodes from the unified per-episode store (built by codemimic.data.build_store).

The store is the single runtime source of truth — one directory per episode:

    <root>/<task>/<episode_uid>/
        episode.json        # metadata + env_kwargs snapshot (written last = completeness marker)
        episode.npz         # states (T,D) · actions_lerobot (T,12) · actions_env (T,12)
        ep_meta.json        # verbatim robocasa episode meta (reset recipe input)
        model.xml.gz        # recorded kitchen scene XML
        frames/             # <camera>_first.jpg / <camera>_last.jpg per camera
        videos/             # <camera>.mp4 per-episode clip (not read at sim time)

No lerobot / pandas dependencies — stdlib + numpy only, importable in the sim env.
"""

from __future__ import annotations

import functools
import glob
import gzip
import json
import os
from dataclasses import dataclass

import numpy as np

DEFAULT_EPISODES_ROOT = "/scratch/cgao304/dev/agentic/coda/artifacts/episodes"

CAMERAS = ["agentview_left", "agentview_right", "eye_in_hand"]


@dataclass
class Episode:
    episode_uid: str
    task: str
    instruction: str
    length: int
    fps: float
    episode_dir: str
    env_name: str
    env_kwargs: dict
    source: dict                    # {source_prefix, source_episode_index, v3_episode_index}
    gt_actions_env: np.ndarray      # (T, 12) robosuite ordering
    gt_actions_lerobot: np.ndarray  # (T, 12) lerobot ordering
    states: np.ndarray              # (T, D) flattened mujoco states
    model_xml: str
    ep_meta: dict

    @property
    def initial_state(self) -> np.ndarray:
        return self.states[0]

    @property
    def final_state(self) -> np.ndarray:
        return self.states[-1]


@functools.lru_cache(maxsize=1)
def _uid_to_dir(root: str) -> dict[str, str]:
    return {
        os.path.basename(os.path.dirname(p)): os.path.dirname(p)
        for p in glob.glob(os.path.join(root, "*", "*", "episode.json"))
    }


def episode_dir(episode_uid: str, root: str = DEFAULT_EPISODES_ROOT) -> str:
    d = _uid_to_dir(root).get(episode_uid)
    if d is None:
        raise KeyError(f"unknown episode_uid {episode_uid!r} under {root}")
    return d


def load_episode(episode_uid: str, root: str = DEFAULT_EPISODES_ROOT) -> Episode:
    d = episode_dir(episode_uid, root)
    with open(os.path.join(d, "episode.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "ep_meta.json")) as f:
        ep_meta = json.load(f)
    with gzip.open(os.path.join(d, "model.xml.gz"), "rt") as f:
        model_xml = f.read()
    arrays = np.load(os.path.join(d, "episode.npz"))

    return Episode(
        episode_uid=meta["episode_uid"],
        task=meta["task"],
        instruction=meta["instruction"],
        length=meta["length"],
        fps=meta["fps"],
        episode_dir=d,
        env_name=meta["env_name"],
        env_kwargs=meta["env_kwargs"],
        source=meta["source"],
        gt_actions_env=arrays["actions_env"],
        gt_actions_lerobot=arrays["actions_lerobot"],
        states=arrays["states"],
        model_xml=model_xml,
        ep_meta=ep_meta,
    )


def list_uids(root: str = DEFAULT_EPISODES_ROOT) -> list[str]:
    return sorted(_uid_to_dir(root).keys())


def uid_task(episode_uid: str, root: str = DEFAULT_EPISODES_ROOT) -> str:
    return os.path.basename(os.path.dirname(episode_dir(episode_uid, root)))
