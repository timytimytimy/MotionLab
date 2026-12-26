#!/usr/bin/env bash
# Never write model inputs or snapshots inside the repository.
set -euo pipefail
: "${MOTIONLAB_PRIVATE:?Set MOTIONLAB_PRIVATE to the extracted CPU 135 directory}"
D="$(cd "$MOTIONLAB_PRIVATE" && pwd -P)"
cd "$(dirname "$0")/.."
export MOTIONLAB_PRIVATE="$D" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export TSM_DIR="$D/donors" PYTHONPATH="$PWD/scripts:$PWD/tests"
python scripts/local_check.py --physics
O="$(mktemp -d "$D/hands.XXXXXXXX")"
echo "Results $O"
export DN_PROBE="$O/probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
args=("$TSM_DIR" "$DN_PROBE" "$D/upper")
python -m unittest test_trc_spacing
for kg in 5 20; do
  python scripts/trc_hand_fit.py "${args[@]}" "$D" "$O" "$O/private_$kg" "$kg" --interior
  for kind in balance mesh; do
    mv "$O/${kind}_$kg.csv" "$O/interior_${kind}_$kg.csv"
  done
  for dt in 0.5 0.25; do
    python scripts/trc_hand_trial.py "${args[@]}" "$O" "$O" "$kg" "$dt"
  done
done
python scripts/trc_hand_action.py "${args[@]}" "$O" "$O" 20
python scripts/trc_hand_trial.py "${args[@]}" "$O" "$O" 20 0.25 --pulse
python scripts/trc_hand_review.py "$O"
