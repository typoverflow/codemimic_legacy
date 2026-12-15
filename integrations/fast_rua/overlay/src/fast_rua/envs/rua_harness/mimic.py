"""Host-only motion reward for verified LIBERO Panda demonstrations, sampled at 20 Hz."""

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np


def reference_path(directory, digest):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid demonstration key")
    return Path(directory) / f"{digest}.npz"


def validate_training(directory, train_files, filtering, *, sampling="demo", weight=0.25, adaptive=False):
    """Reject unpaired layouts before scheduling workers, including late Hydra overrides."""
    manifest = Path(directory) / "episodes.json"
    if list(train_files) != [str(manifest)]:
        raise ValueError("Mimic training must use the generated episodes.json")
    if sampling not in ("task", "demo"):
        raise ValueError("CodeMimic expects task or demo sampling")
    if not 0 <= float(weight) <= 1:
        raise ValueError("MIMIC_WEIGHT must be in [0, 1]")
    if filtering.enable and filtering.metric not in ("success", "policy_reward"):
        raise ValueError("Filter on binary success or on policy_reward")
    if adaptive and (not filtering.enable or filtering.metric != "success"):
        raise ValueError("Adaptive sampling needs binary success filtering")
    build = manifest.with_name("build.json")
    if build.exists() and json.loads(build.read_text()).get("split") in ("eval", "unused"):
        raise ValueError("CodeMimic training cannot use an eval or unused split")
    dataset = json.loads(manifest.read_text())
    rows = dataset["env"]
    expected = "fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv"
    if dataset["env_class"] != expected or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty LIBERO demonstration dataset")
    seen = set()
    for row in rows:
        fields = ("suite", "task_id", "trial_id", "demo_key")
        if set(row) != set(fields) or any(not isinstance(row[k], list) or len(row[k]) != 1 for k in fields):
            raise ValueError("Each demonstration requires exactly one task, layout and reference")
        suite, task_id, trial_id, digest = (row[k][0] for k in fields)
        key = suite, task_id, trial_id
        if key in seen:
            raise ValueError(f"Duplicate demonstration {key}")
        seen.add(key)
        if not reference_path(directory, digest).is_file():
            raise ValueError(f"Missing demonstration for {key}")


def load_reference(directory, digest, key):
    payload = reference_path(directory, digest).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Demonstration checksum mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        scene = json.loads(data["scene"].item())
        motion = data["motion"]
    if tuple(scene["key"][:3]) != key:
        raise ValueError("Wrong demonstration for this layout")
    return scene, MotionCoverage(motion)


def _distance(a, b):
    """Panda has a fixed base. Compare grip position (m), SO(3) angle (rad) and finger gap (m)."""
    position = np.sum(((a[..., :3] - b[..., :3]) / 0.08) ** 2, axis=-1)
    trace = np.sum(a[..., 3:12] * b[..., 3:12], axis=-1)
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    return position + (angle / 0.824) ** 2 + ((a[..., 12] - b[..., 12]) / 0.08) ** 2


class MotionCoverage:
    """Optimal monotone matching of each demo frame to a policy frame, with reset pinned.

    best[j] scores the demo prefix through j using policy frames seen so far. A new
    frame can cover any suffix of that prefix, including the empty suffix. Subtracting
    the cumulative scores turns that maximization into one prefix maximum. O(L) state.
    """

    def __init__(self, reference):
        self.demo = np.asarray(reference, dtype=np.float64)
        if self.demo.ndim != 2 or self.demo.shape[1] != 13 or len(self.demo) < 2 or not np.isfinite(self.demo).all():
            raise ValueError("Expected a finite reference with reset and at least one action")
        self.frames = 0
        self.path = 0.0
        self.demo_path = np.sqrt(_distance(self.demo[1:], self.demo[:-1])).sum()
        self.times = np.arange(len(self.demo))
        self.hold = float(np.exp(-0.5 * _distance(self.demo[0], self.demo)).mean())

    def extend(self, samples, steps):
        samples = np.asarray(samples, dtype=np.float64)
        if samples.shape != (steps + 1 - self.frames, 13) or not np.isfinite(samples).all():
            raise ValueError("Missing or non-finite simulator evidence")
        for sample in samples:
            lag = np.maximum(0, self.frames - self.times) / len(self.demo)
            prefix = np.cumsum(np.exp(-0.5 * _distance(sample, self.demo) - lag))
            if not self.frames:
                if not np.allclose(sample, self.demo[0], rtol=0, atol=1e-8):
                    raise ValueError("Reference and agent reset poses differ")
                self.best = prefix
            else:
                self.path += float(np.sqrt(_distance(sample, self.previous)))
                # Frame zero can only match the reset. Later frames may be reused.
                self.best = prefix + np.maximum.accumulate(self.best - prefix)
            self.previous = sample
            self.frames += 1

    def metrics(self):
        coverage = float(np.clip(self.best[-1] / len(self.demo), 0, 1)) if self.frames > 1 else 0.0
        return dict(coverage=coverage, hold_coverage=self.hold, path_ratio=float(self.path / max(0.5, self.demo_path)))


def mixed_reward(success, coverage, weight):
    if not 0 <= weight <= 1 or not 0 <= coverage <= 1:
        raise ValueError("Expected mimic weight and coverage in [0, 1]")
    return (1 - weight) * float(success) + weight * coverage
