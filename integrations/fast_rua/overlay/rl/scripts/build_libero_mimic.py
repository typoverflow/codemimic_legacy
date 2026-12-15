"""Compile a split of LIBERO HDF5 demos into verified, replayable training rows."""

import argparse
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from rua_harness.benches.arm import quat_matrix
from rua_harness.benches.libero import protocol as P
from rua_harness.benches.libero.demonstration import runtime
from rua_harness.benches.libero.sim import LiberoSim, task_of

ENV = "fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv"


def kept_indices(actions):
    """OpenVLA no-op removal, preserving changes to the gripper command."""
    indices = []
    for i, action in enumerate(actions):
        moved = np.linalg.norm(action[:6]) >= 1e-4
        if moved or (indices and action[6] != actions[indices[-1], 6]):
            indices.append(i)
    return indices


def load_demo(root, suite, task_id, demo_id):
    import h5py

    task, _, _ = task_of(suite, task_id)
    source = root / suite / f"{task.name}_demo.hdf5"
    with h5py.File(source) as f:
        data = f["data"]
        kwargs = json.loads(data.attrs["env_args"])["env_kwargs"]
        if (
            kwargs["robots"] != ["Panda"]
            or kwargs["control_freq"] != 20
            or kwargs["controller_configs"]["type"] != "OSC_POSE"
        ):
            raise ValueError("Expected a Panda OSC_POSE demonstration at 20 Hz")
        demo = data[f"demo_{demo_id}"]
        states = demo["states"][:]
        actions = demo["actions"][:]
        world = ET.fromstring(demo.attrs["model_file"]).find("worldbody")
    if (
        actions.shape != (len(states), 7)
        or not len(actions)
        or not np.isfinite(actions).all()
        or not np.isfinite(states).all()
    ):
        raise ValueError("Incomplete trajectory")
    # The released scenes predate robosuite 1.5's gripper namespace.
    joints = [j.attrib["name"].replace("gripper0_finger_", "gripper0_right_finger_") for j in world.iter("joint")]
    scene = dict(
        key=[suite, task_id, demo_id, task.name],
        runtime=runtime(),
        joints=joints,
        state=states[0].tolist(),
        fixtures={},
    )
    return scene, actions, states, world


def convert_dressing_frame(scene, model):
    """Align the legacy LIBERO-90 distractor with the target asset's translated child body."""
    old, new = "salad_dressing_1_joint0", "new_salad_dressing_1_joint0"
    if scene["key"][0] != "libero_90" or not scene["key"][3].startswith("LIVING_ROOM_SCENE4_"):
        return
    if old not in scene["joints"]:
        return

    i = scene["joints"].index(old)
    joint = model.joint(i)
    if joint.name != new:
        return  # the normal joint-order check still applies
    child = model.body("new_salad_dressing_1_sald_dressing_body")
    if (
        int(joint.type[0]) != 0  # MuJoCo free joint
        or child.parentid[0] != joint.bodyid[0]
        or not np.allclose(child.quat, [1, 0, 0, 0])
        or not np.allclose(child.pos, [0, 0.05, 0])
    ):
        raise ValueError("Unexpected salad dressing asset transform")
    state = np.asarray(scene["state"], dtype=np.float64)
    q = 1 + int(joint.qposadr[0])
    v = 1 + model.nq + int(joint.dofadr[0])
    rotation = quat_matrix(state[q + 3 : q + 7])
    # The free joint stores world linear velocity but local angular velocity.
    scene["legacy_dressing_center"] = state[q : q + 3].tolist()
    state[q : q + 3] -= rotation @ child.pos
    state[v : v + 3] -= rotation @ np.cross(state[v + 3 : v + 6], child.pos)
    scene["state"] = state.tolist()
    scene["joints"][i] = new


def replay(scene, actions, world):
    suite, task_id, demo_id, _ = scene["key"]
    sim = LiberoSim(P.task_name(suite, task_id), profile="libero", embodiment="panda", camera_config="native")
    try:
        convert_dressing_frame(scene, sim.rs.sim.model._model)
        for obj in sim.rs.fixtures_dict.values():
            name = obj.root_body
            body = world.find(f"body[@name='{name}']")
            if body is None:
                raise ValueError(f"Missing recorded fixture {name}")
            pos = body.get("pos", "0 0 0")
            quat = body.get("quat", "1 0 0 0")
            scene["fixtures"][name] = [float(x) for x in (pos + " " + quat).split()]
        sim.reset(demo_id, scene=scene)
        if "legacy_dressing_center" in scene:
            actual = sim.data.body("new_salad_dressing_1_sald_dressing_body").xpos
            if not np.allclose(actual, scene["legacy_dressing_center"], rtol=0, atol=1e-9):
                raise ValueError("Legacy dressing geometry moved during reset")
        trace = [sim.env.get_sim_state()]
        for action in actions:
            sim.step(action)
            trace.append(sim.env.get_sim_state())
            if sim.over:
                break
        return sim.success, np.stack(sim.motion), np.stack(trace)
    finally:
        sim.close()


def compile_demo(root, out, row, max_arm_rmse_rad=None):
    scene, raw, states, world = load_demo(root, **row)
    kept = kept_indices(raw)
    actions = raw[kept]
    success, motion, trace = replay(scene, actions, world)
    # The source stores pre-action states, with no state after the last action.
    delta = trace[:-1, 1:10] - states[kept[: len(trace) - 1], 1:10]
    report = dict(
        **row,
        task=scene["key"][-1],
        actions=len(kept),
        steps=len(trace) - 1,
        gripper_rmse_m=float(np.sqrt(np.mean((delta[:, 7] - delta[:, 8]) ** 2))) if len(delta) else None,
        arm_rmse_rad=float(np.sqrt(np.mean(delta[:, :7] ** 2))) if len(delta) else None,
    )
    if "legacy_dressing_center" in scene:
        report["frame_conversion"] = "legacy_dressing"
    if not success:
        return dict(report, status="no_success")
    ok, other, replayed = replay(scene, actions, world)
    if not ok or not np.array_equal(trace, replayed) or not np.array_equal(motion, other):
        return dict(report, status="not_repeatable")
    if max_arm_rmse_rad is not None and report["arm_rmse_rad"] > max_arm_rmse_rad:
        return dict(report, status="arm_drift")
    # A content digest in the dataset pins the reset and reference together on every rollout node.
    buffer = io.BytesIO()
    np.savez_compressed(buffer, scene=json.dumps(scene, sort_keys=True), motion=motion)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    (out / f"{digest}.npz").write_bytes(payload)
    return dict(report, status="verified", digest=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="LIBERO-datasets HDF5 root")
    parser.add_argument("selection", type=Path, help="JSON list of {suite,task_id,demo_id} in one split")
    parser.add_argument("out", type=Path, help="new output directory for this split")
    parser.add_argument("--split", choices=("train", "eval", "unused"), default="train")
    parser.add_argument("--max-arm-rmse-rad", type=float, help="Optional source fidelity cutoff, in radians")
    args = parser.parse_args()
    if args.max_arm_rmse_rad is not None and not 0 < args.max_arm_rmse_rad < float("inf"):
        parser.error("Expected a positive finite arm RMSE cutoff")
    rows = json.loads(args.selection.read_text())
    seen = set()
    for row in rows:
        key = row["suite"], row["task_id"], row["demo_id"]
        if (
            key in seen
            or key[0] not in P.DEMO_TASK_COUNTS
            or type(key[1]) is not int
            or not 0 <= key[1] < P.DEMO_TASK_COUNTS[key[0]]
            or type(key[2]) is not int
            or not 0 <= key[2] < 50
        ):
            parser.error(f"Invalid or duplicate demonstration {key}")
        seen.add(key)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "selection.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.out / "build.json").write_text(
        json.dumps(dict(runtime=runtime(), split=args.split, max_arm_rmse_rad=args.max_arm_rmse_rad)) + "\n"
    )
    products = []
    with (args.out / "audit.jsonl").open("w") as audit:
        for row in rows:
            result = compile_demo(args.root, args.out, row, args.max_arm_rmse_rad)
            print(json.dumps(result), file=audit, flush=True)
            if result["status"] == "verified":
                products.append(
                    dict(
                        suite=[row["suite"]],
                        task_id=[row["task_id"]],
                        trial_id=[row["demo_id"]],
                        demo_key=[result["digest"]],
                    )
                )
    if not products:
        raise SystemExit("No verified demos. Inspect audit.jsonl.")
    dataset = dict(env_class=ENV, data_source="suite", env=products)
    (args.out / "episodes.json").write_text(json.dumps(dataset, indent=2) + "\n")
    print(f"Verified {len(products)}/{len(rows)} demonstrations")


if __name__ == "__main__":
    main()
