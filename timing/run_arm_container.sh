#!/usr/bin/env bash
# Time the MPPI plan inside an aarch64 Linux container (needs docker; we used Colima on the
# same Apple M2, so this is "Linux arm64 VM on an M2", NOT Aleph / Orin NX hardware).
# Sources are piped in with tar, so no volume mount is needed.
#   timing/run_arm_container.sh [n_plans]   -> prints JSON lines (jax, numpy, rust)
set -euo pipefail
N=${1:-300}
cd "$(dirname "$0")/.."
JAXV=$(.venv/bin/python -c "import jax; print(jax.__version__)" 2>/dev/null || echo "0.10.0")
NPV=$(.venv/bin/python -c "import numpy; print(numpy.__version__)" 2>/dev/null || echo "2.3.0")
.venv/bin/python timing/bench_mppi.py params /dev/stdout > /tmp/mppi_params_$$.txt 2>/dev/null || true
PRM=$(cat /tmp/mppi_params_$$.txt); rm -f /tmp/mppi_params_$$.txt

tar --no-xattrs -c sim/params.py sim/mppi_attitude.py timing/bench_mppi.py 2>/dev/null |
  docker run --rm -i --platform linux/arm64 -e MPPI_SIGMA_X -e MPPI_LAM -e MPPI_WRATE -e MPPI_WHSAT \
    python:3.12-slim sh -c "
    mkdir /w && cd /w && tar x && pip install -q --root-user-action=ignore jax==$JAXV numpy==$NPV >/dev/null 2>&1 &&
    nproc 1>&2 && python timing/bench_mppi.py jax $N && python timing/bench_mppi.py numpy 20"

tar --no-xattrs -c timing/mppi_rs/Cargo.toml timing/mppi_rs/src 2>/dev/null |
  docker run --rm -i --platform linux/arm64 rust:1-slim sh -c "
    mkdir /w && cd /w && tar x && cd timing/mppi_rs && cargo build --release -q 2>/dev/null &&
    echo '$PRM' > /tmp/p.txt && ./target/release/mppi_rs bench /tmp/p.txt $N | sed 's/}\$/,\"machine\":\"'\$(uname -m)'\",\"system\":\"Linux container\"}/'"
