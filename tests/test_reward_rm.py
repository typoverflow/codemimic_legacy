"""CPU contract test for codemimic.rl.reward_rm.custom_rm (no slime / no sim needed).

Run: envs/prep/bin/python tests/test_reward_rm.py
"""

import asyncio
import sys
import types
from unittest import mock


class FakeSample:
    def __init__(self, response, label="ep00000"):
        self.response = response
        self.label = label
        self.metadata = {}


def main() -> None:
    from codemimic.rl import reward_rm

    args = types.SimpleNamespace(codemimic_sim_url="http://fake:1", codemimic_format_penalty=0.0)

    async def fake_eval(uid, code, **kw):
        assert uid == "ep00000" and "policy" in code
        return dict(reward=0.7, components=dict(exec_ok=1.0), steps_executed=42,
                    terminated_by="terminate", error=None, wall_s=1.0)

    # 1) happy path: code block -> sim reward, metadata stashed
    with mock.patch.object(reward_rm, "evaluate_async", fake_eval):
        s = FakeSample("some text\n```python\ndef policy(obs):\n    return None\n```\ndone")
        r = asyncio.run(reward_rm.custom_rm(args, s))
        assert r == 0.7, r
        assert s.metadata["sim"]["steps_executed"] == 42

    # 2) no code block -> format penalty, no sim call
    async def explode(*a, **kw):
        raise AssertionError("sim must not be called")

    with mock.patch.object(reward_rm, "evaluate_async", explode):
        s = FakeSample("no code here")
        r = asyncio.run(reward_rm.custom_rm(args, s))
        assert r == 0.0, r
        assert s.metadata["sim"]["error"] == "no code block"

    # 3) sim service failure -> 0.0, never raises
    async def broken(*a, **kw):
        raise RuntimeError("connection refused")

    with mock.patch.object(reward_rm, "evaluate_async", broken):
        s = FakeSample("```python\ndef policy(obs): ...\n```")
        r = asyncio.run(reward_rm.custom_rm(args, s))
        assert r == 0.0, r
        assert "sim service error" in s.metadata["sim"]["error"]

    print("test_reward_rm: PASS")


if __name__ == "__main__":
    sys.exit(main())
