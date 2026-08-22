"""M2 throughput check: GRPO-shaped load — n_episodes groups x group_size candidates.

Uses the zero policy (runs the full 1.25x step budget: realistic worst-case cost).
Group affinity means candidates of one episode serialize on one worker after a
single scene load; distinct episodes run in parallel.

Usage:
    envs/sim/bin/python -m codemimic.eval.throughput_check --n-episodes 32 --group-size 8
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time

from codemimic import episode_store
from codemimic.sim import client

ZERO_POLICY = "def policy(obs):\n    return np.zeros(12)\n"


async def run(args) -> None:
    random.seed(0)
    uids = random.sample(episode_store.list_uids(), args.n_episodes)
    jobs = [(uid, i) for uid in uids for i in range(args.group_size)]
    sem = asyncio.Semaphore(args.concurrency)
    lat: list[float] = []

    async def one(uid: str) -> None:
        async with sem:
            t0 = time.time()
            r = await client.evaluate_async(uid, ZERO_POLICY, url=args.url)
            lat.append(time.time() - t0)
            if r.get("error"):
                print("ERROR", uid, str(r["error"])[:80], flush=True)

    t0 = time.time()
    await asyncio.gather(*(one(uid) for uid, _ in jobs))
    wall = time.time() - t0
    lat.sort()
    n = len(jobs)
    print(f"{n} evals ({args.n_episodes} episodes x {args.group_size}) in {wall:.0f}s "
          f"-> {n / wall:.2f} evals/s | latency p50 {lat[n // 2]:.0f}s p95 {lat[int(n * .95)]:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--url", default=client.DEFAULT_URL)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
