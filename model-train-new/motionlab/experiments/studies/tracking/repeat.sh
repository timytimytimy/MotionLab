#!/usr/bin/env bash
# Run in model-train-new with the Python environment activated, no legacy imports.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/mpl" XDG_CACHE_HOME="$PWD/runs/.cache"
seed=${1:?seed}
out=${2:?fresh directory}
mkdir "$out"
cp runs/verified/web.{npz,json} "$out/"
python -u -m motionlab.experiments.studies.tracking.learn "$out" --seed "$seed" > "$out/start.log" 2>&1
python -u -m motionlab.experiments.studies.tracking.ppo "$out" --seed "$seed" > "$out/ppo.log" 2>&1 &
pid=$!
python -u -m motionlab.experiments.studies.tracking.ppo "$out" --seed "$seed" --control > "$out/control.log" 2>&1
wait "$pid"
python -u -m motionlab.experiments.studies.tracking.ppo "$out" --seed "$seed" --warm-only > "$out/only.log" 2>&1
grep '^final ' "$out"/{ppo,control,only}.log
