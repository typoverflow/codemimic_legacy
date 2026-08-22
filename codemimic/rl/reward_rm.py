"""slime custom reward model: score a generated program in the sim service.

Wire with:
    --custom-rm-path codemimic.rl.reward_rm.custom_rm
    --custom-config-path codemimic/rl/config.yaml   # provides args.codemimic_sim_url etc.
    --label-key label                          # sample.label = episode_uid

The RM extracts the last ```python block from sample.response and POSTs it to
the sim reward service. Reward components land in sample.metadata["sim"] for
logging/debugging. Any service failure scores 0.0 rather than raising, so a
sim hiccup can't kill a rollout batch.
"""

from __future__ import annotations

import logging

from codemimic.rl.prompts import extract_code
from codemimic.sim.client import evaluate_async

logger = logging.getLogger(__name__)


async def custom_rm(args, sample, **kwargs) -> float:
    code = extract_code(sample.response or "")
    if code is None:
        _stash(sample, dict(reward=0.0, error="no code block"))
        return float(getattr(args, "codemimic_format_penalty", 0.0))

    try:
        result = await evaluate_async(
            sample.label,
            code,
            url=getattr(args, "codemimic_sim_url", "http://127.0.0.1:8100"),
            timeout=float(getattr(args, "codemimic_sim_request_timeout", 660.0)),
            max_steps_factor=float(getattr(args, "codemimic_max_steps_factor", 1.25)),
            call_timeout_s=float(getattr(args, "codemimic_call_timeout_s", 2.0)),
            total_timeout_s=float(getattr(args, "codemimic_total_timeout_s", 300.0)),
        )
    except Exception as e:  # noqa: BLE001 — never kill the batch on sim errors
        logger.warning(f"sim evaluate failed for {sample.label}: {e!r}")
        _stash(sample, dict(reward=0.0, error=f"sim service error: {e!r}"))
        return 0.0

    _stash(sample, result)
    return float(result.get("reward", 0.0))


def _stash(sample, result: dict) -> None:
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["sim"] = {
        k: result.get(k)
        for k in ("reward", "components", "steps_executed", "terminated_by",
                  "divergence_step", "error", "wall_s")
    }
