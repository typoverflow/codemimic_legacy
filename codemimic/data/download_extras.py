"""Download the RoboCasa365 `extras/` side-cars for every episode in the v3 mirror.

The local LeRobot-v3 mirror lacks the per-episode simulator reset data
(ep_meta.json, model.xml.gz, states.npz) and the dataset-level env metadata
(dataset_meta.json). Those live inside the official RoboCasa365 Box tars,
addressed by the v3 mirror's `source_prefix` episode metadata.

We stream each tar (never storing it on disk) and extract ONLY members under
`extras/`, skipping the mp4/parquet payload we already have locally.

Usage (prep env):
    python -m codemimic.data.download_extras [--only-prefix PREFIX] [--limit N]

Output layout:
    <out>/<source_prefix>/dataset_meta.json
    <out>/<source_prefix>/episode_XXXXXX/{ep_meta.json, model.xml.gz, states.npz}
    <out>/<source_prefix>/.complete           # marker written after full extraction
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile

import requests

from codemimic.data import v3_reader

DEFAULT_OUT = "/scratch/cgao304/dev/agentic/coda/artifacts/robocasa365_extras"
BOX_LINKS_PATH = (
    "/data/cgao304/dev/agentic/coda/third_party/robocasa/robocasa/models/assets/"
    "box_links/box_links_ds.json"
)


def direct_url(shared_url: str) -> str:
    shared_id = shared_url.rstrip("/").split("/")[-1]
    base = shared_url.split("/s/")[0]
    return f"{base}/shared/static/{shared_id}.tar"


def source_prefixes(root: str = v3_reader.V3_ROOT) -> list[str]:
    eps = v3_reader.load_episodes(root)
    return sorted(eps["source_prefix"].unique())


def extract_extras_streaming(url: str, dest: str, chunk_size: int = 1 << 20) -> int:
    """Stream the tar from `url`, writing only members under extras/ into `dest`.

    Returns the number of files extracted. Member paths inside the tars look
    like `lerobot/extras/...` (or `extras/...`); everything else is skipped.
    """
    n = 0
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                parts = member.name.split("/")
                if "extras" not in parts:
                    continue
                rel = "/".join(parts[parts.index("extras") + 1 :])
                if not rel or ".." in rel or rel.startswith("/"):
                    continue
                out_path = os.path.join(dest, rel)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                src = tar.extractfile(member)
                with open(out_path, "wb") as f:
                    shutil.copyfileobj(src, f, chunk_size)
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only-prefix", default=None, help="download a single source_prefix")
    ap.add_argument("--limit", type=int, default=None, help="stop after N prefixes (for testing)")
    args = ap.parse_args()

    with open(BOX_LINKS_PATH) as f:
        box_links = json.load(f)

    prefixes = [args.only_prefix] if args.only_prefix else source_prefixes()
    if args.limit:
        prefixes = prefixes[: args.limit]

    done, failed = 0, []
    for i, prefix in enumerate(prefixes):
        dest = os.path.join(args.out, prefix)
        marker = os.path.join(dest, ".complete")
        if os.path.exists(marker):
            print(f"[{i+1}/{len(prefixes)}] {prefix}: already complete, skipping", flush=True)
            done += 1
            continue
        key = f"{prefix}/lerobot.tar"
        if key not in box_links:
            print(f"[{i+1}/{len(prefixes)}] {prefix}: NO BOX LINK for {key}", flush=True)
            failed.append(prefix)
            continue
        url = direct_url(box_links[key])
        print(f"[{i+1}/{len(prefixes)}] {prefix}: streaming {url}", flush=True)
        try:
            n = extract_extras_streaming(url, dest)
            if n == 0:
                raise RuntimeError("no extras/ members found in tar")
            with open(marker, "w") as f:
                f.write(json.dumps({"files": n}))
            print(f"    -> {n} files", flush=True)
            done += 1
        except Exception as e:  # noqa: BLE001 — keep going, report at the end
            print(f"    -> FAILED: {e}", flush=True)
            failed.append(prefix)

    print(f"complete: {done}/{len(prefixes)}; failed: {failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
