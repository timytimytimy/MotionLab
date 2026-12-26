#!/usr/bin/env bash
# CPU 142. New directory, no optimizer, no external data downloads.
set -euo pipefail
: "${MOTIONLAB_PRIVATE:?Set MOTIONLAB_PRIVATE to the extracted private directory}"
D="$(cd "$MOTIONLAB_PRIVATE" && pwd -P)"
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export TSM_DIR="$D/donors" MOTIONLAB_PRIVATE="$D" PYTHONPATH="$PWD/scripts:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
python scripts/local_check.py --physics
out="$(mktemp -d "$D/squat.XXXXXXXX")"
echo "Local output $out"
export DN_PROBE="$out/probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
for h in 1 0.5 0.25; do
    for variant in original interior; do
        python scripts/squat_live.py "$TSM_DIR" "$DN_PROBE" "$out" "$h" "$variant"
    done
    python scripts/squat_guard.py "$TSM_DIR" "$DN_PROBE" "$out" "$h"
    for mode in native reduced; do
        python scripts/squat_knee.py "$TSM_DIR" "$DN_PROBE" "$out" "$h" "$mode"
    done
done
python scripts/squat_review.py "$out"
