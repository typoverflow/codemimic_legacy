"""Compile and run generated policy code against a live env, under limits.

The code must define:
    policy(obs) -> array-like (12,)   # LeRobot action ordering
    terminate(obs) -> bool            # optional; missing -> never terminates early

Isolation model: the surrounding worker is already a dedicated process
(a MuJoCo crash or leak only kills that worker), so here we only enforce
a restricted namespace, per-call CPU timeouts, and a step budget.
"""

from __future__ import annotations

import math
import signal
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from codemimic.sim.action_order import lerobot_to_env
from codemimic.sim.obs_api import make_obs, obs_from_env

import builtins as _builtins

# Best-effort containment for model-generated code (not adversarial security):
# block I/O, imports, and introspection escape hatches; keep everything a
# legitimate numpy/cv2 policy might use (classes, exceptions, itertools-style
# builtins).
_BLOCKED = {
    "__import__", "open", "exec", "eval", "compile", "input", "breakpoint",
    "exit", "quit", "globals", "locals", "vars", "help", "license", "credits",
    "copyright", "delattr", "setattr",
}
SAFE_BUILTINS = {
    k: getattr(_builtins, k) for k in dir(_builtins)
    if not k.startswith("_") and k not in _BLOCKED
}
SAFE_BUILTINS["__build_class__"] = _builtins.__build_class__  # allow `class` statements
SAFE_BUILTINS["__name__"] = "policy"

_IMPORT_WHITELIST = {"numpy", "math", "cv2", "numpy.linalg"}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    """Models write `import numpy as np` no matter what the prompt says; allow
    exactly the modules that are already provided in the namespace."""
    if name in _IMPORT_WHITELIST or name.split(".")[0] in _IMPORT_WHITELIST:
        return _builtins.__import__(name, globals, locals, fromlist, level)
    raise ImportError(f"import of {name!r} is not allowed (available: np, math, cv2)")


SAFE_BUILTINS["__import__"] = _safe_import


@dataclass
class RolloutResult:
    exec_ok: bool = False
    error: str | None = None
    traceback: str | None = None
    steps_executed: int = 0
    terminated_by: str = "none"  # terminate | budget | exception | timeout
    actions_lerobot: np.ndarray | None = None  # (steps, 12)
    success_any: bool = False       # _check_success() observed True at any step
    success_final: bool = False     # _check_success() at the end
    final_sim_state: np.ndarray | None = None
    wall_s: float = 0.0
    timings: dict = field(default_factory=dict)


class _CallTimeout(Exception):
    pass


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise _CallTimeout()


def compile_code(code: str) -> tuple[dict | None, str | None]:
    """Exec the code string in a restricted namespace; return (namespace, error)."""
    try:
        import cv2  # noqa: PLC0415 — optional heavy import
    except Exception:  # pragma: no cover - cv2 should exist in the sim env
        cv2 = None
    ns = {"__builtins__": SAFE_BUILTINS, "np": np, "numpy": np, "math": math, "cv2": cv2}
    try:
        exec(compile(code, "<policy>", "exec"), ns)  # noqa: S102 — sandboxed by design
    except Exception as e:  # noqa: BLE001
        return None, f"compile/exec failed: {e!r}"
    if not callable(ns.get("policy")):
        return None, "no callable `policy(obs)` defined"
    if "terminate" in ns and not callable(ns["terminate"]):
        return None, "`terminate` is defined but not callable"
    return ns, None


def _timed_call(fn, obs, timeout_s: float):
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return fn(obs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)


def run_policy_code(
    code: str,
    env,
    max_steps: int,
    call_timeout_s: float = 2.0,
    total_timeout_s: float = 300.0,
) -> RolloutResult:
    """Run compiled policy code against `env` (already reset to the episode's
    initial state). Returns a RolloutResult; never raises for policy faults."""
    res = RolloutResult()
    t_start = time.time()

    ns, err = compile_code(code)
    if ns is None:
        res.error, res.terminated_by = err, "exception"
        res.final_sim_state = np.array(env.sim.get_state().flatten())
        return res

    policy, term_fn = ns["policy"], ns.get("terminate")
    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    actions: list[np.ndarray] = []
    obs = obs_from_env(env, 0)
    res.exec_ok = True
    try:
        for t in range(max_steps):
            if time.time() - t_start > total_timeout_s:
                res.terminated_by = "timeout"
                break
            try:
                if term_fn is not None and bool(_timed_call(term_fn, obs, call_timeout_s)):
                    res.terminated_by = "terminate"
                    break
                action = _timed_call(policy, obs, call_timeout_s)
                action = np.asarray(action, dtype=np.float64).reshape(-1)
                if action.shape != (12,) or not np.all(np.isfinite(action)):
                    raise ValueError(f"policy returned invalid action (shape {action.shape})")
                action = np.clip(action, -1.0, 1.0)
            except _CallTimeout:
                res.exec_ok, res.error, res.terminated_by = False, f"policy/terminate call exceeded {call_timeout_s}s at step {t}", "timeout"
                break
            except Exception as e:  # noqa: BLE001
                res.exec_ok, res.error, res.terminated_by = False, repr(e), "exception"
                res.traceback = traceback.format_exc(limit=8)
                break

            actions.append(action)
            raw_obs, _, _, _ = env.step(lerobot_to_env(action))
            obs = make_obs(raw_obs, t + 1)
            if env._check_success():
                res.success_any = True
        else:
            res.terminated_by = "budget"
    finally:
        signal.signal(signal.SIGALRM, prev_handler)

    res.steps_executed = len(actions)
    res.actions_lerobot = np.array(actions) if actions else np.zeros((0, 12))
    res.success_final = bool(env._check_success())
    res.success_any = res.success_any or res.success_final
    res.final_sim_state = np.array(env.sim.get_state().flatten())
    res.wall_s = time.time() - t_start
    return res
