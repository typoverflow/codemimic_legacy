"""Build self-contained per-episode bundles for the sim service and RL prompts.

A bundle references the extras (states/model/ep_meta stay in robocasa365_extras —
single source of truth) and materializes what the v3 mirror stores in shared
files: the episode's GT actions (both orderings) and k prompt frames decoded
from the shared mp4s.

Usage (prep env):
    python -m coda.data.build_bundles [--k-frames 6] [--limit N] [--workers 8]

Bundle layout: <out>/<task>/<episode_uid>/
    bundle.json          # metadata + extras paths
    gt_actions.npz       # lerobot: (T,12), env: (T,12)
    frames/agentview_left_00.jpg ... , eye_in_hand_00.jpg
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from coda.data import v3_reader
from coda.sim.action_order import lerobot_to_env

DEFAULT_INDEX = "/scratch/cgao304/dev/agentic/coda/artifacts/index.parquet"
DEFAULT_OUT = "/scratch/cgao304/dev/agentic/coda/artifacts/bundles"
FPS = 20.0


def build_one(row: dict, out_root: str, k_frames: int) -> str:
    from PIL import Image

    uid, task = row["episode_uid"], row["task"]
    dest = os.path.join(out_root, task, uid)
    marker = os.path.join(dest, "bundle.json")
    if os.path.exists(marker):
        return uid
    os.makedirs(os.path.join(dest, "frames"), exist_ok=True)

    actions_lerobot = v3_reader.episode_actions(row["episode_index"])
    np.savez_compressed(
        os.path.join(dest, "gt_actions.npz"),
        lerobot=actions_lerobot,
        env=lerobot_to_env(actions_lerobot),
    )

    duration = row["length"] / FPS
    ts = [duration * i / max(k_frames - 1, 1) for i in range(k_frames)]
    frame_files: list[str] = []
    for cam, stamps in (
        ("robot0_agentview_left", ts),
        ("robot0_eye_in_hand", [0.0]),
    ):
        key = f"observation.images.{cam}"
        frames = v3_reader.decode_frames(row["episode_index"], key, stamps)
        for i, (t, img) in enumerate(zip(stamps, frames)):
            name = f"{cam.replace('robot0_', '')}_{i:02d}.jpg"
            Image.fromarray(img).save(os.path.join(dest, "frames", name), quality=90)
            frame_files.append(name)

    meta = dict(
        episode_uid=uid,
        episode_index=int(row["episode_index"]),
        task=task,
        instruction=row["instruction"],
        length=int(row["length"]),
        fps=FPS,
        extras_dir=row["extras_dir"],
        dataset_meta=row["dataset_meta"],
        frame_files=frame_files,
        frame_timestamps=dict(agentview_left=ts, eye_in_hand=[0.0]),
    )
    tmp = marker + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, marker)  # bundle.json last: its presence marks completeness
    return uid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--k-frames", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_parquet(args.index)
    if args.limit:
        df = df.iloc[: args.limit]
    rows = df.to_dict("records")

    done, failed = 0, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(build_one, r, args.out, args.k_frames): r["episode_uid"] for r in rows}
        for fut in as_completed(futs):
            uid = futs[fut]
            try:
                fut.result()
                done += 1
                if done % 250 == 0:
                    print(f"{done}/{len(rows)}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append((uid, str(e)))

    print(f"bundles built: {done}/{len(rows)}; failed: {len(failed)}")
    for uid, err in failed[:10]:
        print("  FAILED", uid, err)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
