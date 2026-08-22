"""Build the unified per-episode store from the v3 mirror + downloaded extras.

Replaces build_index.py + build_bundles.py. One store, one directory per
episode (see codemimic.episode_store for the layout). Sources are read in grouped
single passes over the v3 mirror's shared files:

  stage A  actions + reset data: one read per shared data parquet; extras
           (ep_meta.json, model.xml.gz) hardlinked; states + GT actions (both
           orderings) repacked into episode.npz
  stage B  per-episode video clips + first/last stills: one sequential decode
           per shared mp4 (no seeking), split into per-episode h264 clips
  stage C  episode.json (written last = completeness marker) + manifest.parquet

Idempotent/resumable: every stage skips episodes whose outputs already exist.

Usage (prep env):
    python -m codemimic.data.build_store [--workers 8] [--only-task CloseDrawer] [--limit N]
    python -m codemimic.data.build_store --verify   # validate the finished store
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from codemimic.data import v3_reader
from codemimic.sim.action_order import lerobot_to_env

DEFAULT_EXTRAS_ROOT = "/scratch/cgao304/dev/agentic/coda/artifacts/robocasa365_extras"
DEFAULT_OUT = "/scratch/cgao304/dev/agentic/coda/artifacts/episodes"
FPS = 20.0
CAMERAS = ["agentview_left", "agentview_right", "eye_in_hand"]
SCHEMA_VERSION = 1


# ---------------------------------------------------------------- enumeration

def enumerate_episodes(v3_root: str, extras_root: str) -> pd.DataFrame:
    """One row per episode with everything the builder needs; drops episodes
    with missing extras (hard-fails if any are missing — the extras download
    is complete for this dataset)."""
    eps = v3_reader.load_episodes(v3_root)
    rows, missing = [], []
    for _, ep in eps.iterrows():
        prefix = ep["source_prefix"]
        extras_dir = os.path.join(extras_root, prefix, f"episode_{int(ep['source_episode_index']):06d}")
        if not all(
            os.path.exists(os.path.join(extras_dir, f))
            for f in ("ep_meta.json", "model.xml.gz", "states.npz")
        ):
            missing.append(extras_dir)
            continue
        row = dict(
            episode_uid=f"ep{int(ep['episode_index']):05d}",
            episode_index=int(ep["episode_index"]),
            task=prefix.split("/")[2],
            instruction=ep["tasks"][0] if len(ep["tasks"]) else "",
            length=int(ep["length"]),
            source_prefix=prefix,
            source_episode_index=int(ep["source_episode_index"]),
            extras_dir=extras_dir,
            dataset_meta=os.path.join(extras_root, prefix, "dataset_meta.json"),
            data_chunk=int(ep["data/chunk_index"]),
            data_file=int(ep["data/file_index"]),
        )
        for cam in CAMERAS:
            key = f"videos/observation.images.robot0_{cam}"
            row[f"{cam}_chunk"] = int(ep[f"{key}/chunk_index"])
            row[f"{cam}_file"] = int(ep[f"{key}/file_index"])
            row[f"{cam}_from"] = float(ep[f"{key}/from_timestamp"])
            row[f"{cam}_to"] = float(ep[f"{key}/to_timestamp"])
        rows.append(row)
    if missing:
        raise SystemExit(f"missing extras for {len(missing)} episodes, e.g. {missing[:3]}")
    return pd.DataFrame(rows)


def episode_dest(out_root: str, row) -> str:
    return os.path.join(out_root, row["task"], row["episode_uid"])


def _link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ------------------------------------------------------------------- stage A

def build_npz_group(rows: list[dict], v3_root: str, out_root: str) -> int:
    """All episodes sharing one data parquet: read it once, write episode.npz
    + hardlink extras for each."""
    todo = []
    for row in rows:
        dest = episode_dest(out_root, row)
        if not (
            os.path.exists(os.path.join(dest, "episode.npz"))
            and os.path.exists(os.path.join(dest, "ep_meta.json"))
            and os.path.exists(os.path.join(dest, "model.xml.gz"))
        ):
            todo.append(row)
    if not todo:
        return 0

    path = os.path.join(
        v3_root, "data",
        f"chunk-{todo[0]['data_chunk']:03d}", f"file-{todo[0]['data_file']:03d}.parquet",
    )
    df = pd.read_parquet(path, columns=["episode_index", "frame_index", "action"])
    by_ep = {int(k): g.sort_values("frame_index") for k, g in df.groupby("episode_index")}

    for row in todo:
        dest = episode_dest(out_root, row)
        os.makedirs(dest, exist_ok=True)
        actions = np.stack(by_ep[row["episode_index"]]["action"].to_numpy())
        states = np.load(os.path.join(row["extras_dir"], "states.npz"))["states"]
        tmp = os.path.join(dest, "episode.tmp.npz")  # savez appends .npz if missing
        np.savez_compressed(
            tmp, states=states, actions_lerobot=actions, actions_env=lerobot_to_env(actions)
        )
        os.replace(tmp, os.path.join(dest, "episode.npz"))
        _link_or_copy(os.path.join(row["extras_dir"], "ep_meta.json"), os.path.join(dest, "ep_meta.json"))
        _link_or_copy(os.path.join(row["extras_dir"], "model.xml.gz"), os.path.join(dest, "model.xml.gz"))
    return len(todo)


# ------------------------------------------------------------------- stage B

def split_video_group(rows: list[dict], camera: str, v3_root: str, out_root: str) -> dict[str, int]:
    """All episodes sharing one mp4 of one camera: decode sequentially once,
    encode per-episode clips + first/last stills. Returns uid -> frames written."""
    import av
    from PIL import Image

    done_name = f"{camera}.mp4"
    segs = sorted(
        (
            row for row in rows
            if not os.path.exists(os.path.join(episode_dest(out_root, row), "videos", done_name))
        ),
        key=lambda r: r[f"{camera}_from"],
    )
    if not segs:
        return {}

    src = os.path.join(
        v3_root, "videos", f"observation.images.robot0_{camera}",
        f"chunk-{segs[0][f'{camera}_chunk']:03d}", f"file-{segs[0][f'{camera}_file']:03d}.mp4",
    )
    counts: dict[str, int] = {}
    si = 0
    out = vs = None
    tmp_path = final_path = None
    first_img = last_img = None
    frames_dir = None

    def open_clip(row):
        nonlocal out, vs, tmp_path, final_path, frames_dir
        dest = episode_dest(out_root, row)
        os.makedirs(os.path.join(dest, "videos"), exist_ok=True)
        frames_dir = os.path.join(dest, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        final_path = os.path.join(dest, "videos", done_name)
        tmp_path = final_path + ".tmp.mp4"
        out = av.open(tmp_path, "w")
        vs = out.add_stream("libx264", rate=int(FPS))
        vs.width, vs.height = 256, 256
        vs.pix_fmt = "yuv420p"
        vs.options = {"crf": "18", "preset": "veryfast"}

    def close_clip(row):
        nonlocal out, vs, first_img, last_img
        out.mux(vs.encode())  # flush
        out.close()
        os.replace(tmp_path, final_path)
        if first_img is not None:
            Image.fromarray(first_img).save(os.path.join(frames_dir, f"{camera}_first.jpg"), quality=90)
        if last_img is not None:
            Image.fromarray(last_img).save(os.path.join(frames_dir, f"{camera}_last.jpg"), quality=90)
        out = vs = None
        first_img = last_img = None

    with av.open(src) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            t = frame.time or 0.0
            # advance past finished segments
            while si < len(segs) and t >= segs[si][f"{camera}_to"] - 1e-3:
                if out is not None:
                    close_clip(segs[si])
                si += 1
            if si >= len(segs):
                break
            row = segs[si]
            if t < row[f"{camera}_from"] - 1e-3:
                continue
            if out is None:
                open_clip(row)
            img = frame.to_ndarray(format="rgb24")
            if first_img is None:
                first_img = img
            last_img = img
            out.mux(vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
            counts[row["episode_uid"]] = counts.get(row["episode_uid"], 0) + 1
        if out is not None and si < len(segs):
            close_clip(segs[si])
    return counts


# ------------------------------------------------------------------- stage C

def write_episode_json(row: dict, out_root: str, meta_cache: dict) -> bool:
    dest = episode_dest(out_root, row)
    marker = os.path.join(dest, "episode.json")
    if os.path.exists(marker):
        return True
    needed = ["episode.npz", "ep_meta.json", "model.xml.gz"]
    needed += [os.path.join("videos", f"{c}.mp4") for c in CAMERAS]
    needed += [os.path.join("frames", f"{c}_{w}.jpg") for c in CAMERAS for w in ("first", "last")]
    if not all(os.path.exists(os.path.join(dest, f)) for f in needed):
        return False

    if row["dataset_meta"] not in meta_cache:
        with open(row["dataset_meta"]) as f:
            meta_cache[row["dataset_meta"]] = json.load(f)
    env_args = meta_cache[row["dataset_meta"]]["env_args"]

    meta = dict(
        schema_version=SCHEMA_VERSION,
        episode_uid=row["episode_uid"],
        task=row["task"],
        instruction=row["instruction"],
        length=row["length"],
        fps=FPS,
        env_name=env_args["env_name"],
        env_kwargs=env_args["env_kwargs"],
        env_versions={
            k: env_args.get(k) for k in ("env_version", "robosuite_version", "mujoco_version")
        },
        source=dict(
            source_prefix=row["source_prefix"],
            source_episode_index=row["source_episode_index"],
            v3_episode_index=row["episode_index"],
        ),
        cameras=CAMERAS,
    )
    tmp = marker + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, marker)
    return True


# --------------------------------------------------------------------- build

def build(args) -> None:
    df = enumerate_episodes(args.v3_root, args.extras_root)
    if args.only_task:
        df = df[df.task.isin(args.only_task.split(","))]
    if args.limit:
        df = df.iloc[: args.limit]
    rows = df.to_dict("records")
    print(f"building store for {len(rows)} episodes -> {args.out}")

    # stage A: npz + extras, grouped by shared data parquet
    a_groups: dict[tuple, list[dict]] = {}
    for row in rows:
        a_groups.setdefault((row["data_chunk"], row["data_file"]), []).append(row)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(build_npz_group, g, args.v3_root, args.out) for g in a_groups.values()]
        built = sum(f.result() for f in as_completed(futs))
    print(f"stage A: {built} episode.npz written ({len(a_groups)} parquet groups)")

    # stage B: videos, grouped by (camera, shared mp4)
    b_groups: dict[tuple, list[dict]] = {}
    for row in rows:
        for cam in CAMERAS:
            b_groups.setdefault((cam, row[f"{cam}_chunk"], row[f"{cam}_file"]), []).append(row)
    mismatches = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(split_video_group, g, cam, args.v3_root, args.out): (cam, ck, fk)
            for (cam, ck, fk), g in b_groups.items()
        }
        lengths = {row["episode_uid"]: row["length"] for row in rows}
        done = 0
        for fut in as_completed(futs):
            cam = futs[fut][0]
            for uid, n in fut.result().items():
                if abs(n - lengths[uid]) > 1:
                    mismatches.append((uid, cam, n, lengths[uid]))
            done += 1
            print(f"stage B: {done}/{len(futs)} video groups", flush=True)
    if mismatches:
        for m in mismatches[:10]:
            print("  FRAME-COUNT MISMATCH", m)
        raise SystemExit(f"{len(mismatches)} clip frame-count mismatches")

    # stage C: episode.json + manifest
    meta_cache: dict = {}
    complete = [row for row in rows if write_episode_json(row, args.out, meta_cache)]
    print(f"stage C: {len(complete)}/{len(rows)} episodes complete")
    if len(complete) != len(rows):
        raise SystemExit("incomplete episodes remain — re-run to resume")
    write_manifest(args.out)


def write_manifest(out_root: str) -> None:
    rows = []
    for p in sorted(glob.glob(os.path.join(out_root, "*", "*", "episode.json"))):
        with open(p) as f:
            m = json.load(f)
        rows.append({k: m[k] for k in ("episode_uid", "task", "instruction", "length")})
    pd.DataFrame(rows).to_parquet(os.path.join(out_root, "manifest.parquet"), index=False)
    print(f"manifest.parquet: {len(rows)} episodes")


# -------------------------------------------------------------------- verify

def verify(args) -> None:
    from codemimic import episode_store

    df = enumerate_episodes(args.v3_root, args.extras_root)
    uids = episode_store.list_uids(args.out)
    manifest = pd.read_parquet(os.path.join(args.out, "manifest.parquet"))
    assert len(uids) == len(df) == len(manifest), (len(uids), len(df), len(manifest))

    old_bundles = "/scratch/cgao304/dev/agentic/coda/artifacts/bundles"
    bad = 0
    for i, row in enumerate(df.to_dict("records")):
        uid = row["episode_uid"]
        try:
            ep = episode_store.load_episode(uid, args.out)
            assert ep.task == row["task"] and ep.instruction == row["instruction"]
            assert len(ep.gt_actions_lerobot) == len(ep.gt_actions_env) == ep.length == row["length"]
            assert ep.states.ndim == 2 and len(ep.states) >= ep.length
            assert ep.env_name and isinstance(ep.env_kwargs, dict)
            # states byte-equal to the extras source
            src = np.load(os.path.join(row["extras_dir"], "states.npz"))["states"]
            assert np.array_equal(ep.states, src), "states mismatch vs extras"
            # actions byte-equal to the old bundles (while they still exist)
            old_npz = os.path.join(old_bundles, row["task"], uid, "gt_actions.npz")
            if os.path.exists(old_npz):
                old = np.load(old_npz)
                assert np.array_equal(ep.gt_actions_lerobot, old["lerobot"]), "lerobot actions mismatch"
                assert np.array_equal(ep.gt_actions_env, old["env"]), "env actions mismatch"
            d = ep.episode_dir
            for cam in CAMERAS:
                assert os.path.getsize(os.path.join(d, "videos", f"{cam}.mp4")) > 0
                for w in ("first", "last"):
                    assert os.path.getsize(os.path.join(d, "frames", f"{cam}_{w}.jpg")) > 0
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"VERIFY FAIL {uid}: {e!r}")
        if (i + 1) % 500 == 0:
            print(f"verified {i + 1}/{len(df)}", flush=True)
    print(f"verify: {len(df) - bad}/{len(df)} episodes OK")
    raise SystemExit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-root", default=v3_reader.V3_ROOT)
    ap.add_argument("--extras-root", default=DEFAULT_EXTRAS_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only-task", default=None)
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify(args)
    elif args.manifest_only:
        write_manifest(args.out)
    else:
        build(args)


if __name__ == "__main__":
    main()
