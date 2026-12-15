"""Run with PYTHONPATH=src:harness/src python -m pytest tests/test_libero_mimic.py."""

import hashlib
import itertools
import json

import numpy as np
import pytest

from fast_rua.agent_loop.episode import Episode
from fast_rua.envs.rua_harness.mimic import MotionCoverage, load_reference, mixed_reward


def pose(x=0.0, angle=0.0, gap=0.0):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([x, 0, 0, c, -s, 0, s, c, 0, 0, 0, 1, gap])


def exhaustive(agent, demo):
    def similarity(i, j):
        a, b = agent[i], demo[j]
        r = a[3:12].reshape(3, 3).T @ b[3:12].reshape(3, 3)
        theta = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
        d = (np.linalg.norm(a[:3] - b[:3]) / 0.08) ** 2 + (theta / 0.824) ** 2 + ((a[-1] - b[-1]) / 0.08) ** 2
        return np.exp(-d / 2 - max(0, i - j) / len(demo))

    return max(
        sum(similarity(i, j) for j, i in enumerate((0, *tail))) / len(demo)
        for tail in itertools.combinations_with_replacement(range(len(agent)), len(demo) - 1)
    )


def test_incremental_coverage_matches_exhaustive_alignment():
    demo = [pose(), pose(0.10, 0.1), pose(0.1, 0.2, 0.08), pose(0.3)]
    agent = [pose(), pose(), pose(0.1, 0.3, 0.06), pose(0.3, 0.02), pose(0.12)]
    tracker = MotionCoverage(demo)
    tracker.extend(agent[:1], 0)
    assert tracker.metrics()["coverage"] == 0
    for n in (2, 4, 5):
        tracker.extend(agent[tracker.frames : n], n - 1)
        metrics = tracker.metrics()
        assert metrics["coverage"] == pytest.approx(exhaustive(agent[:n], demo))
        assert metrics["hold_coverage"] <= metrics["coverage"] < 1


def test_replay_and_bad_evidence():
    demo = [pose(), pose(0.1), pose(0.2, 0.4, 0.04)]
    tracker = MotionCoverage(demo)
    tracker.extend(demo, 2)
    assert tracker.metrics()["coverage"] == pytest.approx(1)
    assert tracker.metrics()["path_ratio"] == pytest.approx(1)
    with pytest.raises(ValueError):
        tracker.extend([pose()], 4)
    with pytest.raises(ValueError):
        tracker.extend([pose(np.nan)], 3)
    with pytest.raises(ValueError):
        MotionCoverage(demo).extend([pose(0.1)], 0)


@pytest.mark.parametrize("weight", [0, 0.25, 1])
@pytest.mark.parametrize("success", [True, False])
def test_score_does_not_change_success(weight, success):
    episode = Episode({})
    reward = mixed_reward(success, 0.4, weight)
    episode.update(
        dict(
            actions=[1], rewards=[float(success)], done=True, reward_metrics={"coverage": 0.4, "policy_reward": reward}
        )
    )
    assert episode.success is success
    assert episode.score == pytest.approx((1 - weight) * success + weight * 0.4)
    assert episode.record()["coverage"] == 0.4
    assert episode.chunk_rewards == [float(success)]


def test_budget_and_default_reward():
    episode = Episode({})
    episode.update(dict(actions=[1], rewards=[], done=False, reward_metrics={"coverage": 0.4, "policy_reward": 0.1}))
    assert episode.score == 0.1 and not episode.done and not episode.success
    ordinary = Episode({})
    ordinary.update(dict(actions=[1], rewards=[1], done=True))
    assert ordinary.score == 1 and "policy_reward" not in ordinary.record()


@pytest.mark.parametrize("weight", [float("nan"), -0.01, 1.01])
def test_invalid_weight(weight):
    with pytest.raises(ValueError):
        mixed_reward(True, 0.4, weight)


def test_pinned_cache(tmp_path):
    key = ("libero_goal", 0, 1)
    path = tmp_path / "temp.npz"
    np.savez(path, scene=json.dumps({"key": [*key, "task"]}), motion=[pose(), pose(0.1)])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path = path.rename(tmp_path / f"{digest}.npz")
    assert load_reference(tmp_path, digest, key)[1].frames == 0
    with pytest.raises(ValueError, match="Wrong demonstration"):
        load_reference(tmp_path, digest, ("libero_goal", 0, 2))
    with pytest.raises(ValueError):
        load_reference(tmp_path, "../bad", key)
    path.write_bytes(b"stale")
    with pytest.raises(ValueError, match="checksum"):
        load_reference(tmp_path, digest, key)
    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path, "a" * 64, key)


def test_training_requires_paired_rows(tmp_path):
    from types import SimpleNamespace

    from fast_rua.envs.rua_harness.mimic import validate_training

    digest = "a" * 64
    (tmp_path / f"{digest}.npz").touch()
    manifest = tmp_path / "episodes.json"
    filtering = SimpleNamespace(enable=True, metric="success")
    row = dict(suite=["libero_goal"], task_id=[0], trial_id=[1], demo_key=[digest])
    data = dict(env_class="fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv", env=[row])
    manifest.write_text(json.dumps(data))
    validate_training(tmp_path, [str(manifest)], filtering)
    with pytest.raises(ValueError, match="binary"):
        validate_training(tmp_path, [str(manifest)], SimpleNamespace(enable=True, metric="reward"))
    row["trial_id"].append(2)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="exactly one"):
        validate_training(tmp_path, [str(manifest)], filtering)


def test_trim_only_repeated_noops():
    from rl.scripts.build_libero_mimic import kept_indices

    commands = np.zeros((6, 7))
    commands[1, 0] = 0.1
    commands[3:, 6] = 1
    commands[-1, 0] = 1e-4
    assert kept_indices(commands) == [1, 3, 5]


def test_scene_identity_and_fixture_parity(monkeypatch):
    from types import SimpleNamespace as NS

    from rua_harness.benches.libero import demonstration

    monkeypatch.setattr(demonstration, "runtime", lambda: {})
    cabinet = NS(pos=np.zeros(3), quat=np.zeros(4))
    model = NS(njnt=1, nq=1, nv=1, joint=lambda i: NS(name="joint"), body=lambda name: cabinet)
    rs = NS(control_freq=20, sim=NS(model=NS(_model=model)), fixtures_dict={"cabinet": NS(root_body="fixture")})
    state = np.zeros(3)
    env = NS(set_init_state=lambda x: np.copyto(state, x), get_sim_state=lambda: state, check_success=lambda: False)
    sim = NS(rs=rs, env=env, profile="libero", embodiment="panda", suite="libero_goal", index=0, info=NS(name="task"))
    scene = dict(
        runtime={},
        key=["libero_goal", 0, 1, "task"],
        joints=["joint"],
        state=[0.25, 1.0, 2.0],
        fixtures={"fixture": [0.03, 0.2, 0.9, 1.0, 0, 0, 0]},
    )
    demonstration.restore(sim, 1, scene)
    np.testing.assert_allclose(cabinet.pos, [0.03, 0.2, 0.9])
    np.testing.assert_allclose(state, scene["state"])
    with pytest.raises(ValueError, match="belong"):
        demonstration.restore(sim, 2, scene)
    with pytest.raises(ValueError, match="order"):
        demonstration.restore(sim, 1, dict(scene, joints=["other"]))
    with pytest.raises(ValueError, match="fixtures"):
        demonstration.restore(sim, 1, dict(scene, fixtures={}))


def test_libero_90_is_separate_from_pro():
    from fast_rua.envs.rua_harness.libero_gso import LiberoGsoEnv
    from rua_harness.benches.libero import protocol

    assert protocol.official_steps("libero_90_t89") == 520
    assert protocol.DEMO_TASK_COUNTS["libero_90"] == 90
    assert len(protocol.test_tasks()) == 156
    assert LiberoGsoEnv("libero_90", 89, 49).task_id == 89
    for suite, task, trial in [("libero_90", 90, 0), ("libero_10", 10, 0), ("libero_90", 10, 50)]:
        with pytest.raises(ValueError):
            LiberoGsoEnv(suite, task, trial)


def test_legacy_dressing_pose_and_velocity():
    from types import SimpleNamespace as NS

    from rl.scripts.build_libero_mimic import convert_dressing_frame

    joint = NS(name="new_salad_dressing_1_joint0", type=[0], bodyid=[1], qposadr=[0], dofadr=[0])
    child = NS(parentid=[1], quat=[1, 0, 0, 0], pos=[0, 0.05, 0])
    model = NS(joint=lambda i: joint, body=lambda name: child, nq=7)
    scene = dict(
        key=["libero_90", 60, 0, "LIVING_ROOM_SCENE4_test"],
        joints=["salad_dressing_1_joint0"],
        state=[0, 1, 2, 3, 0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 2],
    )
    convert_dressing_frame(scene, model)
    assert scene["joints"] == [joint.name]
    assert scene["legacy_dressing_center"] == [1, 2, 3]
    np.testing.assert_allclose(scene["state"][1:4], [1, 2, 2.95])
    np.testing.assert_allclose(scene["state"][8:11], [0, 0.1, 0])
    converted = json.dumps(scene)
    convert_dressing_frame(scene, model)
    assert json.dumps(scene) == converted


def demo_rows():
    return [
        {"env": json.dumps(dict(suite=suite, task_id=task, trial_id=i, demo_key=f"{suite}-{task}-{i}"))}
        for suite, task, n in (("libero_goal", 0, 2), ("libero_goal", 1, 1), ("libero_90", 0, 5))
        for i in range(n)
    ]


def test_task_rounds_and_decks_cross_epoch_boundaries():
    from fast_rua.trainer.task_sampling import TaskSampler

    rows = demo_rows()
    sampler = TaskSampler(rows, 42)
    draws = list(sampler) + list(sampler) + list(sampler)
    assert len(draws) == 3 * len(rows)
    tasks = [0, 0, 1, 2, 2, 2, 2, 2]
    for start in range(0, len(draws), 3):
        assert {tasks[i] for i in draws[start : start + 3]} == {0, 1, 2}
    for group in ([0, 1], [2], [3, 4, 5, 6, 7]):
        deck = [i for i in draws if i in group]
        for start in range(0, len(deck), len(group)):
            cycle = deck[start : start + len(group)]
            assert len(set(cycle)) == len(cycle)


def test_task_sampler_resume_and_selection_guard():
    from fast_rua.trainer.task_sampling import TaskSampler

    rows = demo_rows()
    sampler = TaskSampler(rows, 9)
    it = iter(sampler)
    list(itertools.islice(it, 3))
    state = sampler.state_dict()
    resumed = TaskSampler(rows, 9)
    resumed.load_state_dict(state)
    assert list(it) == list(resumed)
    assert list(sampler) == list(resumed)
    for changed in (TaskSampler(rows, 42), TaskSampler(rows[::-1], 9)):
        with pytest.raises(ValueError, match="changed"):
            changed.load_state_dict(state)


def test_mimic_mode_guards(tmp_path):
    from types import SimpleNamespace

    from fast_rua.envs.rua_harness.mimic import validate_training

    paths = [str(tmp_path / "episodes.json")]
    filtering = SimpleNamespace(enable=True, metric="policy_reward")
    with pytest.raises(ValueError, match="binary"):
        validate_training(tmp_path, paths, filtering, adaptive=True)
    with pytest.raises(ValueError, match="task or demo"):
        validate_training(tmp_path, paths, filtering, sampling="other")
    with pytest.raises(ValueError, match="WEIGHT"):
        validate_training(tmp_path, paths, filtering, weight=float("nan"))
    for split in ("eval", "unused"):
        (tmp_path / "build.json").write_text(json.dumps(dict(split=split)))
        with pytest.raises(ValueError, match="split"):
            validate_training(tmp_path, paths, filtering)
