"""Recorded Panda resets for LIBERO. Never load a demonstration XML into the simulator."""

from importlib.metadata import version

import numpy as np


def runtime():
    return {name: version(name) for name in ("mujoco", "robosuite", "rpent-liberopro")}


def restore(sim, seed, scene):
    """Apply the fixture poses outside qpos, then restore time, qpos and qvel."""
    if (
        sim.profile != "libero"
        or sim.embodiment != "panda"
        or sim.rs.control_freq != 20
        or scene["runtime"] != runtime()
    ):
        raise ValueError("Reference needs the same 20 Hz LIBERO Panda runtime")
    key = (sim.suite, sim.index, seed, sim.info.name)
    if tuple(scene["key"]) != key:
        raise ValueError(f"Demonstration does not belong to {key}")
    model = sim.rs.sim.model._model
    joints = [model.joint(i).name for i in range(model.njnt)]
    if joints != scene["joints"]:
        raise ValueError("Demonstration joint order differs from live model")
    state = np.asarray(scene["state"], dtype=np.float64)
    if state.shape != (1 + model.nq + model.nv,) or not np.isfinite(state).all():
        raise ValueError("Invalid initial state")
    fixtures = {obj.root_body for obj in sim.rs.fixtures_dict.values()}
    if fixtures != set(scene["fixtures"]):
        raise ValueError("Incompatible LIBERO fixtures")
    for name in fixtures:
        pose = np.asarray(scene["fixtures"][name], dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1):
            raise ValueError(f"Invalid fixture pose for {name}")
        body = model.body(name)
        body.pos[:] = pose[:3]
        body.quat[:] = pose[3:]
    sim.env.set_init_state(state)
    if not np.allclose(sim.env.get_sim_state(), state, rtol=0, atol=1e-9) or sim.env.check_success():
        raise ValueError("Initial state mismatch or task already solved")
    for name in fixtures:
        body = model.body(name)
        if not np.allclose(np.r_[body.pos, body.quat], scene["fixtures"][name], rtol=0, atol=1e-9):
            raise ValueError(f"Fixture reset mismatch for {name}")


def pose_sample(sim):
    """A rigid change of base/tool axes preserves distances and relative rotation angles."""
    tcp = sim.tcp()
    return np.r_[tcp[:3, 3], tcp[:3, :3].ravel(), sim.finger_width()]
