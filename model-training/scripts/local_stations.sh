#!/usr/bin/env bash
set -euo pipefail
: "${MOTIONLAB_PRIVATE:?Set MOTIONLAB_PRIVATE to the extracted CPU 135 directory}"
D="$(cd "$MOTIONLAB_PRIVATE" && pwd -P)"
cd "$(dirname "$0")/.."
export MOTIONLAB_PRIVATE="$D" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export TSM_DIR="$D/donors" PYTHONPATH="$PWD/scripts:$PWD/tests"
python scripts/local_check.py --physics
python -m unittest test_lift_station
O="$(mktemp -d "$D/stations.XXXXXXXX")"
echo "Results $O"
export DN_PROBE="$O/probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
args=("$TSM_DIR" "$DN_PROBE" "$D/upper")
python scripts/trc_hand_fit.py "${args[@]}" "$D" "$O" "$O/private_20" 20 --interior
python scripts/lift_probe.py "${args[@]}" "$O"
python scripts/lift_review.py "$O"
