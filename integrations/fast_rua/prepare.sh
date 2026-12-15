#!/usr/bin/env bash
# Materialize the integration in a new directory. The base commit is part of the interface.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
dest=${1:?Usage: prepare.sh NEW_DIRECTORY}
base=e69330b628375ea5730c02f2395afef6130f0f5c
url=${FAST_RUA_URL:-https://github.com/roboterax/Fast-RUA.git}
mkdir -- "$dest"
git -C "$dest" init -q
git -C "$dest" remote add origin "$url"
git -C "$dest" fetch --no-tags --depth=1 origin "$base"
git -C "$dest" checkout -q --detach "$base"
git -C "$dest" apply --check "$here/hooks.patch"
git -C "$dest" apply "$here/hooks.patch"
cp -R "$here/overlay/." "$dest/"
echo "Prepared Fast-RUA in $dest. See $dest/rl/libero_mimic.md."
