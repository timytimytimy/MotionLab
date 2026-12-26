#!/usr/bin/env bash
# CPU diagnostic only. Use a fresh directory, never overwrite a previous result.
set -euo pipefail
: "${MOTIONLAB_PRIVATE:?Set MOTIONLAB_PRIVATE to the extracted private directory}"
D="$(cd "$MOTIONLAB_PRIVATE" && pwd -P)"
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export TSM_DIR="$D/donors" MOTIONLAB_PRIVATE="$D" PYTHONPATH="$PWD/scripts:$PWD/tests"
python scripts/local_check.py --physics
O="$(mktemp -d "$D/replay.XXXXXXXX")"
echo "Local output $O"
export DN_PROBE="$O/dn_probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
python -m unittest test_trc_recruit test_trc_static_bar
for kg in 5 20; do
    python scripts/trc_loaded_session.py "$TSM_DIR" "$DN_PROBE" "$D/upper" "$D/private_$kg" "$O" "$kg"
done
python scripts/local_check.py --replay "$O"
