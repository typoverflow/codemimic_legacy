"""Build the master episode index joining the v3 mirror with the downloaded extras.

Every episode is an independent, equally-eligible training sample (user decision:
no task-level differentiation for training). Task name / horizon are kept only
because the simulator needs them to construct the env and bound rollouts.

Usage (prep env):
    python -m catp.data.build_index [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from catp.data import v3_reader

DEFAULT_EXTRAS_ROOT = "/scratch/cgao304/dev/agentic/catp/artifacts/robocasa365_extras"
DEFAULT_OUT = "/scratch/cgao304/dev/agentic/catp/artifacts/index.parquet"

# horizons from robocasa's dataset registry are looked up at sim time; here we
# record episode length so the sim can bound rollouts at 1.25x demo length too.


def build(extras_root: str = DEFAULT_EXTRAS_ROOT, root: str = v3_reader.V3_ROOT) -> pd.DataFrame:
    eps = v3_reader.load_episodes(root)
    rows = []
    missing = 0
    for _, ep in eps.iterrows():
        prefix = ep["source_prefix"]
        src_idx = int(ep["source_episode_index"])
        extras_dir = os.path.join(extras_root, prefix, f"episode_{src_idx:06d}")
        ok = all(
            os.path.exists(os.path.join(extras_dir, f))
            for f in ("ep_meta.json", "model.xml.gz", "states.npz")
        )
        if not ok:
            missing += 1
            continue
        task = prefix.split("/")[2]
        instruction = ep["tasks"][0] if len(ep["tasks"]) else ""
        rows.append(
            dict(
                episode_uid=f"ep{int(ep['episode_index']):05d}",
                episode_index=int(ep["episode_index"]),
                task=task,
                instruction=instruction,
                length=int(ep["length"]),
                source_prefix=prefix,
                source_episode_index=src_idx,
                extras_dir=extras_dir,
                dataset_meta=os.path.join(extras_root, prefix, "dataset_meta.json"),
            )
        )
    df = pd.DataFrame(rows)
    print(f"indexed {len(df)} episodes; missing extras for {missing}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras-root", default=DEFAULT_EXTRAS_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    df = build(args.extras_root)
    df.to_parquet(args.out, index=False)
    stats = df.groupby("task").size()
    print(f"wrote {args.out}: {len(df)} episodes, {df['task'].nunique()} tasks")
    print(json.dumps({"min_eps_per_task": int(stats.min()), "max_eps_per_task": int(stats.max())}))


if __name__ == "__main__":
    main()
