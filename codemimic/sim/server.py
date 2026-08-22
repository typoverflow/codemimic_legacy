"""FastAPI reward service wrapping a pool of sim worker processes.

Routing: requests for the same episode_uid always hit the same worker
(hash-affinity), so all GRPO candidates of one episode share one expensive
scene load and then reset in milliseconds.

Run (sim env, host):
    MUJOCO_GL=egl envs/sim/bin/python -m codemimic.sim.server --workers 16 --port 8100
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import multiprocessing as mp
import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

from codemimic import episode_store
from codemimic.sim.worker import worker_main

app = FastAPI(title="codemimic sim reward service")
STATE: dict = {}


class EvaluateRequest(BaseModel):
    episode_uid: str
    code: str
    max_steps_factor: float = 1.25
    call_timeout_s: float = 2.0
    total_timeout_s: float = 300.0


class WorkerHandle:
    def __init__(self, worker_id: int, args):
        self.worker_id = worker_id
        self.args = args
        self.lock = asyncio.Lock()
        self.evals = 0
        self.spawn()

    def spawn(self) -> None:
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=worker_main,
            args=(child, self.worker_id, self.args.num_gpus, self.args.episodes_root, {}),
            daemon=True,
        )
        self.proc.start()
        child.close()
        ready = self.conn.recv()  # blocks until worker imports finish
        assert ready.get("status") == "ready"
        self.evals = 0

    def respawn(self) -> None:
        try:
            self.proc.kill()
        except Exception:  # noqa: BLE001
            pass
        self.spawn()

    async def evaluate(self, job: dict, request_timeout_s: float = 600.0) -> dict:
        loop = asyncio.get_running_loop()
        async with self.lock:
            self.conn.send(job)
            try:
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, self.conn.recv), timeout=request_timeout_s
                )
            except (asyncio.TimeoutError, EOFError, BrokenPipeError) as e:
                await loop.run_in_executor(None, self.respawn)
                return dict(
                    status="error", episode_uid=job.get("episode_uid"), reward=0.0,
                    components=dict(action_sim=0.0, final_state=0.0, success=0.0, exec_ok=0.0),
                    error=f"worker {self.worker_id} died or timed out ({e!r}); respawned",
                )
            self.evals += 1
            if self.evals >= self.args.max_evals_per_worker:
                await loop.run_in_executor(None, self.respawn)
            return result


@app.post("/evaluate")
async def evaluate(req: EvaluateRequest) -> dict:
    workers: list[WorkerHandle] = STATE["workers"]
    idx = int(hashlib.sha1(req.episode_uid.encode()).hexdigest(), 16) % len(workers)
    t0 = time.time()
    result = await workers[idx].evaluate(req.model_dump())
    result["service_s"] = round(time.time() - t0, 2)
    STATE["n_requests"] = STATE.get("n_requests", 0) + 1
    return result


@app.get("/health")
async def health() -> dict:
    workers: list[WorkerHandle] = STATE["workers"]
    return dict(
        workers=len(workers),
        alive=sum(w.proc.is_alive() for w in workers),
        n_requests=STATE.get("n_requests", 0),
        n_episodes=len(episode_store.list_uids(STATE["args"].episodes_root)),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--episodes-root", default=episode_store.DEFAULT_EPISODES_ROOT)
    ap.add_argument("--max-evals-per-worker", type=int, default=200)
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    STATE["args"] = args
    print(f"spawning {args.workers} workers...", flush=True)
    STATE["workers"] = [WorkerHandle(i, args) for i in range(args.workers)]
    print("workers ready", flush=True)

    import uvicorn  # noqa: PLC0415

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
