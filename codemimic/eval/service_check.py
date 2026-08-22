"""M2 verification: probe the reward service end-to-end without reference policies.

Probes per episode:
  replay  — GT actions embedded as a constant in the code (known-good upper baseline;
            validates the full code->actions->sim->reward path)
  zero    — outputs zeros, never terminates early (weak baseline)
  garbage — not even python
  raiser  — raises at step 3
  hang    — infinite loop inside policy() (must hit the call timeout)

Expected ordering: replay >> zero >= {garbage, raiser, hang}; server stays healthy.

Usage:
    envs/sim/bin/python -m codemimic.eval.service_check --episodes ep00000,ep00100,... [--concurrency 8]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np

from codemimic import episode_store
from codemimic.sim import client

REPLAY_TEMPLATE = """
GT = np.array({actions})
def policy(obs):
    t = obs["t"]
    if t < len(GT):
        return GT[t]
    return np.zeros(12)
def terminate(obs):
    return obs["t"] >= len(GT)
"""

ZERO_POLICY = """
def policy(obs):
    return np.zeros(12)
"""

GARBAGE = "this is not python at all {{{"

RAISER = """
def policy(obs):
    if obs["t"] >= 3:
        raise ValueError("boom")
    return np.zeros(12)
"""

HANG = """
def policy(obs):
    while True:
        pass
"""


def make_probes(uid: str) -> dict[str, str]:
    bundle = episode_store.load_episode(uid)
    acts = np.round(bundle.gt_actions_lerobot, 5).tolist()
    return {
        "replay": REPLAY_TEMPLATE.format(actions=json.dumps(acts)),
        "zero": ZERO_POLICY,
        "garbage": GARBAGE,
        "raiser": RAISER,
        "hang": HANG,
    }


async def run(args) -> None:
    uids = args.episodes.split(",")
    jobs = [(uid, name, code) for uid in uids for name, code in make_probes(uid).items()]
    sem = asyncio.Semaphore(args.concurrency)
    results = {}

    async def one(uid, name, code):
        async with sem:
            t0 = time.time()
            r = await client.evaluate_async(uid, code, url=args.url, call_timeout_s=2.0)
            r["client_s"] = round(time.time() - t0, 1)
            results[(uid, name)] = r
            print(f"{uid} {name:8s} reward={r['reward']:.3f} {r.get('components')} "
                  f"steps={r.get('steps_executed')} by={r.get('terminated_by')} "
                  f"{r['client_s']}s err={str(r.get('error'))[:60]}", flush=True)

    t0 = time.time()
    await asyncio.gather(*(one(*j) for j in jobs))
    wall = time.time() - t0

    print(f"\n=== {len(jobs)} evals in {wall:.0f}s ({len(jobs)/wall:.2f}/s) ===")
    ok = True
    for uid in uids:
        rep, zero = results[(uid, "replay")], results[(uid, "zero")]
        bad = max(results[(uid, n)]["reward"] for n in ("garbage", "raiser", "hang"))
        line = f"{uid}: replay={rep['reward']:.3f} zero={zero['reward']:.3f} bad_max={bad:.3f}"
        if not (rep["reward"] > zero["reward"] and rep["components"]["action_sim"] > 0.8):
            ok = False
            line += "  <-- UNEXPECTED"
        print(line)
    print("service_check:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--url", default=client.DEFAULT_URL)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
