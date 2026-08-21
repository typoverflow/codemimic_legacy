"""M3: offline evaluation of a frozen VLM on the code-writing task.

Samples episodes, prompts the model served by sglang (OpenAI chat API) with the
exact training prompt, draws k programs per episode, scores each through the
sim reward service, and reports per-task exec_ok / reward mean & within-group
std / success — the go/no-go signal for RL-from-base.

Usage (prep env; sglang on :30000, sim service on :8100):
    python -m coda.eval.offline_eval --n-episodes 10 --k 4 [--tasks CloseDrawer,...]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np
import pandas as pd

from coda.rl.prompts import build_messages, extract_code
from coda.sim import client as sim_client

INDEX = "/scratch/cgao304/dev/agentic/coda/artifacts/index.parquet"
BUNDLES = "/scratch/cgao304/dev/agentic/coda/artifacts/bundles"


async def generate_codes(args, bundle_dir: str, k: int) -> list[str | None]:
    import httpx

    messages = build_messages(bundle_dir)
    # sglang rejects n>1 alongside image inputs -> k parallel n=1 requests
    # (radix/prefix cache makes the shared prompt nearly free after the first).
    payload = dict(
        model="default", messages=messages, n=1,
        temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens,
    )
    async with httpx.AsyncClient(timeout=600.0) as http:
        async def one() -> str | None:
            resp = await http.post(f"{args.llm_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            return extract_code(resp.json()["choices"][0]["message"]["content"] or "")

        return list(await asyncio.gather(*(one() for _ in range(k))))


async def run(args) -> None:
    df = pd.read_parquet(INDEX)
    if args.tasks:
        df = df[df.task.isin(args.tasks.split(","))]
    rng = np.random.default_rng(0)
    picks = (
        df.groupby("task", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), 2), random_state=0))
        .sample(min(args.n_episodes, len(df)), random_state=0)
        if args.tasks is None
        else df.sample(min(args.n_episodes, len(df)), random_state=0)
    )
    print(f"evaluating {len(picks)} episodes x {args.k} samples", flush=True)

    sem_llm, sem_sim = asyncio.Semaphore(4), asyncio.Semaphore(16)
    rows = []

    async def eval_episode(row) -> None:
        bundle_dir = f"{BUNDLES}/{row.task}/{row.episode_uid}"
        async with sem_llm:
            try:
                codes = await generate_codes(args, bundle_dir, args.k)
            except Exception as e:  # noqa: BLE001
                print(f"{row.episode_uid} LLM FAILED: {e!r}", flush=True)
                return

        async def score(i: int, code: str | None) -> None:
            if code is None:
                rows.append(dict(episode_uid=row.episode_uid, task=row.task, sample=i,
                                 parsed=0, reward=0.0, exec_ok=0.0, success=0.0,
                                 action_sim=0.0, final_state=0.0, steps=0))
                return
            async with sem_sim:
                r = await sim_client.evaluate_async(row.episode_uid, code, url=args.sim_url)
            c = r.get("components", {})
            rows.append(dict(episode_uid=row.episode_uid, task=row.task, sample=i, parsed=1,
                             reward=r.get("reward", 0.0), exec_ok=c.get("exec_ok", 0.0),
                             success=c.get("success", 0.0), action_sim=c.get("action_sim", 0.0),
                             final_state=c.get("final_state", 0.0),
                             steps=r.get("steps_executed", 0), error=str(r.get("error"))[:80]))

        await asyncio.gather(*(score(i, code) for i, code in enumerate(codes)))
        got = [r for r in rows if r["episode_uid"] == row.episode_uid]
        print(f"{row.episode_uid} [{row.task}] rewards="
              f"{[round(g['reward'], 3) for g in sorted(got, key=lambda g: g['sample'])]}", flush=True)

    t0 = time.time()
    await asyncio.gather(*(eval_episode(row) for row in picks.itertuples()))
    if not rows:
        print("no samples scored — every episode failed before scoring; see errors above")
        raise SystemExit(1)
    res = pd.DataFrame(rows)
    res.to_json(args.out, orient="records", lines=True)

    print(f"\n=== offline eval: {len(res)} scored samples in {time.time() - t0:.0f}s ===")
    per_task = res.groupby("task").agg(
        n=("reward", "size"), parsed=("parsed", "mean"), exec_ok=("exec_ok", "mean"),
        reward_mean=("reward", "mean"), reward_max=("reward", "max"),
        success=("success", "mean"), action_sim=("action_sim", "mean"),
    ).round(3)
    print(per_task.to_string())
    grp_std = res.groupby("episode_uid")["reward"].std().fillna(0.0)
    print(f"\noverall: parsed {res['parsed'].mean():.1%} | exec_ok {res['exec_ok'].mean():.1%} | "
          f"reward {res['reward'].mean():.3f} | success {res['success'].mean():.1%} | "
          f"episodes with within-group reward std > 0.01: {(grp_std > 0.01).mean():.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=10)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--llm-url", default="http://127.0.0.1:30000")
    ap.add_argument("--sim-url", default="http://127.0.0.1:8100")
    ap.add_argument("--out", default="/scratch/cgao304/dev/agentic/coda/artifacts/offline_eval.jsonl")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
