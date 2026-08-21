"""Emit train/eval parquet files for slime's --prompt-data loader.

Columns:
    problem: full prompt text with one `<image>` placeholder per frame
             (slime splits on the placeholders and interleaves the images)
    images:  list of absolute frame paths (loader accepts paths)
    label:   episode_uid — routed to sample.label, which the custom RM uses
             to address the sim reward service

Usage (prep env):
    python -m catp.rl.build_dataset \
        --tasks CloseDrawer,CloseMicrowave,CloseCabinet,TurnOnMicrowave,OpenDrawer \
        --eval-frac 0.1 --out-dir /scratch/cgao304/dev/agentic/catp/artifacts/rl_data
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from catp.rl.prompts import SYSTEM_PROMPT, USER_TEMPLATE

INDEX = "/scratch/cgao304/dev/agentic/catp/artifacts/index.parquet"
BUNDLES = "/scratch/cgao304/dev/agentic/catp/artifacts/bundles"


def build_problem(bundle_dir: str) -> tuple[str, list[str]] | None:
    meta_path = os.path.join(bundle_dir, "bundle.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    frames = [os.path.join(bundle_dir, "frames", n) for n in meta["frame_files"]]
    n_agent = sum(1 for n in meta["frame_files"] if n.startswith("agentview"))
    user = USER_TEMPLATE.format(
        instruction=meta["instruction"],
        length=meta["length"],
        seconds=meta["length"] / meta["fps"],
        n_frames=n_agent,
        frame_tokens="<image>" * len(frames),
    ).strip()
    # single user turn: system content prepended (slime's loader applies the
    # chat template to the problem text as one user message)
    return SYSTEM_PROMPT + "\n\n---\n\n" + user, frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None, help="comma-separated; default all")
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--out-dir", default="/scratch/cgao304/dev/agentic/catp/artifacts/rl_data")
    args = ap.parse_args()

    df = pd.read_parquet(INDEX)
    if args.tasks:
        df = df[df.task.isin(args.tasks.split(","))]

    rows = []
    for r in df.itertuples():
        built = build_problem(f"{BUNDLES}/{r.task}/{r.episode_uid}")
        if built is None:
            continue
        problem, frames = built
        rows.append(dict(problem=problem, images=frames, label=r.episode_uid, task=r.task))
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
