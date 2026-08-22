"""Thin HTTP client for the sim reward service.

Importable from the slime docker container — depends only on httpx.
"""

from __future__ import annotations

import os

import httpx

DEFAULT_URL = os.environ.get("CodeMimic_SIM_URL", "http://127.0.0.1:8100")


def evaluate(episode_uid: str, code: str, url: str = DEFAULT_URL, timeout: float = 660.0, **kwargs) -> dict:
    resp = httpx.post(f"{url}/evaluate", json=dict(episode_uid=episode_uid, code=code, **kwargs), timeout=timeout)
    resp.raise_for_status()
    return resp.json()


async def evaluate_async(episode_uid: str, code: str, url: str = DEFAULT_URL, timeout: float = 660.0, **kwargs) -> dict:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{url}/evaluate", json=dict(episode_uid=episode_uid, code=code, **kwargs))
        resp.raise_for_status()
        return resp.json()


def health(url: str = DEFAULT_URL) -> dict:
    resp = httpx.get(f"{url}/health", timeout=30.0)
    resp.raise_for_status()
    return resp.json()
