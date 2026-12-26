#!/usr/bin/env bash
# Reuse CPU 137 inputs. Always compile the native probe from source locally.
set -euo pipefail
: "${MOTIONLAB_PRIVATE:?Set MOTIONLAB_PRIVATE to the CPU 135 private directory}"
D="$(cd "$MOTIONLAB_PRIVATE" && pwd -P)"
S="$(cd "${1:?Pass the Results directory printed by local_stations.sh}" && pwd -P)"
cd "$(dirname "$0")/.."
export MOTIONLAB_PRIVATE="$D" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export TSM_DIR="$D/donors" PYTHONPATH="$PWD/scripts:$PWD/tests"
python scripts/local_check.py --physics
python scripts/lift_review.py "$S"
python -m unittest test_lift_station test_lift_transfer
O="$(mktemp -d "$D/transfer.XXXXXXXX")"
echo "Results $O"
export DN_PROBE="$O/probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
args=("$TSM_DIR" "$DN_PROBE" "$D/upper")
python scripts/lift_transfer.py "${args[@]}" "$S" "$O"
python scripts/lift_palm.py "${args[@]}" "$O"
python scripts/lift_refine.py "${args[@]}" "$S" "$O"
python scripts/lift_verify.py "$O"
