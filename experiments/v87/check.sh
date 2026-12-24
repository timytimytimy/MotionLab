#!/usr/bin/env bash
# Run from the repository root. Store large, derived files outside the repository.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
: "${RLU:?OpenSim geometry file required}" "${S1:?GroundLink s001}" "${S2:?GroundLink s002}"
out=${1:?output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
v=experiments/v87
old=experiments/v79
l=experiments/v81
if [[ ! -s "$out/previous/all" ]]; then
 : "${V81:?V81 worktree required}"
 (cd "$V81" && bash experiments/v79/capture.sh "$out/previous")
fi
python "$v/wall.py" "$out/previous/all"
python "$v/screen.py" "$out/previous/all"
python "$v/hip.py" "$RLU" > "$out/angles"
python experiments/v80/grid.py "$RLU" "$out/previous/squat" > "$out/grid"
node experiments/v80/grid.mjs "$out/grid"
python experiments/m4/ground_check.py "$S1" "$S2" > "$out/ground"
node --test --test-concurrency=2 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
node "$v/interventions.mjs"
bash "$old/capture.sh" "$out/final"
python "$v/compare.py" "$out/previous/all" "$out/final/all"
python "$v/residual.py" "$out/previous/all" "$out/final/all"
python "$old/wrench.py" "$out/final/all" > "$out/wrench"
python "$old/classify.py" "$out/final/all" > "$out/classes"
python "$v/screen.py" "$out/final/all"
python "$v/wall.py" "$out/final/all"
python "$old/native_hip.py" "$RLU" "$out/final/all" > "$out/hip"
bash "$l/run.sh" . "$out/promoted" v87promoted
bash "$l/run.sh" . "$out/cold" v87cold
cmp "$out/promoted/all" "$out/cold/all"
python "$v/evidence.py" "$out/hip" "$out/ground" "$out/wrench" "$out/classes"
node "$v/science.mjs" | tee "$out/directions"
node "$l/speed.mjs" | tee "$out/speed"
