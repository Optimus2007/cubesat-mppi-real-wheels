#!/usr/bin/env bash
# Fetch the elodin cube-sat example at the pinned commit and generate sim/cubesat_sim.py.
# With --source, also unpack the drone example, editor source and docs to third_party/elodin.
set -euo pipefail
SHA=66345801b1f61128d84c51aa494cac1cee3e13a8
cd "$(dirname "$0")/.."
mkdir -p third_party
curl -sSfL -o third_party/cube-sat-main.py \
  "https://raw.githubusercontent.com/elodin-sys/elodin/${SHA}/examples/cube-sat/main.py"
python sim/make_sim.py third_party/cube-sat-main.py sim/cubesat_sim.py
if [ "${1:-}" = "--source" ]; then
  mkdir -p third_party/elodin
  curl -sSfL "https://codeload.github.com/elodin-sys/elodin/tar.gz/${SHA}" \
    | tar xz -C third_party/elodin --strip-components=1 \
      "elodin-${SHA}/examples/drone" "elodin-${SHA}/libs/elodin-editor/src" "elodin-${SHA}/docs/public"
fi
