#!/usr/bin/env bash
# Use the same inputs as CPU 137 and 138, without changing the supplied directories.
set -euo pipefail
: "${MOTIONLAB_PRIVATE:?Set MOTIONLAB_PRIVATE to the CPU 135 private directory}"
D="$(cd "$MOTIONLAB_PRIVATE" && pwd -P)"
S="$(cd "${1:?Pass the CPU 137 stations directory}" && pwd -P)"
T="$(cd "${2:?Pass the CPU 138 transfer directory}" && pwd -P)"
cd "$(dirname "$0")/.."
export MOTIONLAB_PRIVATE="$D" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export TSM_DIR="$D/donors" PYTHONPATH="$PWD/scripts:$PWD/tests"
python scripts/local_check.py --physics
python scripts/lift_review.py "$S"
python scripts/lift_wrist_review.py
python -m unittest test_lift_station test_lift_transfer test_lift_wrist
O="$(mktemp -d "$D/wrist.XXXXXXXX")"
echo "Results $O"
export DN_PROBE="$O/probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
args=("$TSM_DIR" "$DN_PROBE" "$D/upper")
python scripts/lift_wrist.py "${args[@]}" "$T" "$O"
python scripts/lift_thumb.py "${args[@]}" "$O"
python scripts/lift_index.py "${args[@]}" "$O"
python scripts/lift_opposition.py "${args[@]}" "$O"
python scripts/lift_shoulder.py "${args[@]}" "$S" "$O"
python scripts/lift_wrist_review.py "$O"
