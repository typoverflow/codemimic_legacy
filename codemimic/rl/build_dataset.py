"""Emit train/eval parquet files for slime's --prompt-data loader.

Columns:
    problem: full prompt text with one `<image>` placeholder per frame
             (slime splits on the placeholders and interleaves the images)
    images:  list of absolute frame paths (loader accepts paths; frames are
             decoded from the store's per-episode clips and materialized
             under <out-dir>/frames/<episode_uid>/)
    label:   episode_uid — routed to sample.label, which the custom RM uses
             to address the sim reward service

Usage (prep env):
    python -m codemimic.rl.build_dataset \
        --tasks CloseDrawer,CloseMicrowave,CloseCabinet,TurnOnMicrowave,OpenDrawer \
        --eval-frac 0.1 --out-dir /scratch/cgao304/dev/agentic/coda/artifacts/rl_data
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from codemimic import episode_store
from codemimic.data.frame_decode import prompt_frames
from codemimic.rl.prompts import K_AGENTVIEW_FRAMES, SYSTEM_PROMPT, USER_TEMPLATE


def build_problem(episode_dir: str, frames_out: str) -> tuple[str, list[str]]:
    from PIL import Image

    with open(os.path.join(episode_dir, "episode.json")) as f:
        meta = json.load(f)
    images, names = prompt_frames(episode_dir, meta["length"], meta["fps"], k=K_AGENTVIEW_FRAMES)
    os.makedirs(frames_out, exist_ok=True)
    frames = []
    for img, name in zip(images, names):
        path = os.path.join(frames_out, name)
        if not os.path.exists(path):
            Image.fromarray(img).save(path, quality=90)
        frames.append(path)
    user = USER_TEMPLATE.format(
        instruction=meta["instruction"],
        length=meta["length"],
        seconds=meta["length"] / meta["fps"],
        n_frames=K_AGENTVIEW_FRAMES,
        frame_tokens="<image>" * len(frames),
    ).strip()
    # single user turn: system content prepended (slime's loader applies the
    # chat template to the problem text as one user message)
    return SYSTEM_PROMPT + "\n\n---\n\n" + user, frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None, help="comma-separated; default all")
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--out-dir", default="/scratch/cgao304/dev/agentic/coda/artifacts/rl_data")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = episode_store.DEFAULT_EPISODES_ROOT
    df = pd.read_parquet(os.path.join(root, "manifest.parquet"))
    if args.tasks:
        df = df[df.task.isin(args.tasks.split(","))]

    from concurrent.futures import ProcessPoolExecutor

    jobs = [
        (os.path.join(root, r.task, r.episode_uid),
         os.path.join(args.out_dir, "frames", r.episode_uid))
        for r in df.itertuples()
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        built = list(pool.map(build_problem, *zip(*jobs), chunksize=8))
    rows = [
        dict(problem=problem, images=frames, label=r.episode_uid, task=r.task)
        for r, (problem, frames) in zip(df.itertuples(), built)
    ]
    out = pd.DataFrame(rows)

    # split per task by episode
    eval_mask = out.groupby("task", group_keys=False)["task"].transform(
        lambda g: pd.Series([i < max(1, int(len(g) * args.eval_frac)) for i in range(len(g))], index=g.index)
    )
    os.makedirs(args.out_dir, exist_ok=True)
    train, evald = out[~eval_mask], out[eval_mask]
    train.to_parquet(os.path.join(args.out_dir, "train.parquet"), index=False)
    evald.to_parquet(os.path.join(args.out_dir, "eval.parquet"), index=False)
    print(f"wrote {len(train)} train / {len(evald)} eval episodes "
          f"({out['task'].nunique()} tasks) to {args.out_dir}")


if __name__ == "__main__":
    main()
