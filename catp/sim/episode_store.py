"""Load per-episode bundles (built by catp.data.build_bundles) for the sim service.

No lerobot / pandas dependencies — bundles + extras are self-contained
(json / npz / gzip / jpg).
"""

from __future__ import annotations

import functools
import glob
import gzip
import json
import os
from dataclasses import dataclass

import numpy as np

DEFAULT_BUNDLES_ROOT = "/scratch/cgao304/dev/agentic/catp/artifacts/bundles"


@dataclass
class EpisodeBundle:
    episode_uid: str
    task: str
    instruction: str
    length: int
    fps: float
    bundle_dir: str
    extras_dir: str
    env_name: str
    env_kwargs: dict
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
def _uid_to_dir(bundles_root: str) -> dict[str, str]:
    return {
        os.path.basename(d): d
        for d in glob.glob(os.path.join(bundles_root, "*", "*"))
        if os.path.isfile(os.path.join(d, "bundle.json"))
    }


def load_bundle(episode_uid: str, bundles_root: str = DEFAULT_BUNDLES_ROOT) -> EpisodeBundle:
    bundle_dir = _uid_to_dir(bundles_root).get(episode_uid)
    if bundle_dir is None:
        raise KeyError(f"unknown episode_uid {episode_uid!r} under {bundles_root}")

    with open(os.path.join(bundle_dir, "bundle.json")) as f:
        meta = json.load(f)
    with open(meta["dataset_meta"]) as f:
        ds_meta = json.load(f)
    with open(os.path.join(meta["extras_dir"], "ep_meta.json")) as f:
        ep_meta = json.load(f)
    with gzip.open(os.path.join(meta["extras_dir"], "model.xml.gz"), "rt") as f:
        model_xml = f.read()
    states = np.load(os.path.join(meta["extras_dir"], "states.npz"))["states"]
    acts = np.load(os.path.join(bundle_dir, "gt_actions.npz"))

    return EpisodeBundle(
        episode_uid=meta["episode_uid"],
        task=meta["task"],
        instruction=meta["instruction"],
        length=meta["length"],
        fps=meta["fps"],
        bundle_dir=bundle_dir,
        extras_dir=meta["extras_dir"],
        env_name=ds_meta["env_args"]["env_name"],
        env_kwargs=ds_meta["env_args"]["env_kwargs"],
        gt_actions_env=acts["env"],
        gt_actions_lerobot=acts["lerobot"],
        states=states,
        model_xml=model_xml,
        ep_meta=ep_meta,
    )


def list_uids(bundles_root: str = DEFAULT_BUNDLES_ROOT) -> list[str]:
    return sorted(_uid_to_dir(bundles_root).keys())
