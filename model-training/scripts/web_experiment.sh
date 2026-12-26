#!/usr/bin/env bash
# Run from model-training with the private environment sourced.
set -euo pipefail
: "${D:?source the private env.sh first}"
export PYTHONPATH="$D/ppo:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
out=${1:?choose an unused output directory}
mkdir "$out"
node scripts/web_squat.mjs "$out/web.json"
python scripts/web_reference.py "$D" "$out/web.json" "$out/batch"
python scripts/web_reference.py "$D" "$out/web.json" "$out/native" --native
python scripts/web_inverse.py "$D" "$out/seeds" "$out"/native/native-35-{40,60}.npz
for goal in 40 60; do
    base="$out/base$goal"
    src="$out/seeds/native-35-$goal.npz"
    ref="$out/native/native-35-$goal.npz"
    # The independent branch runs before any legacy policy is loaded.
    python -u scripts/web_search.py "$D" "$src" "$out/web$goal" | tee "$out/web$goal.log"
    python scripts/dip_course_replay.py "$D/cloud/mac12/decoder.npz" \
        "$D/cloud/server/run/course01/p0032.zip" "$base/feedback" --depth "$goal" --hard-contact
    python scripts/squat_distill.py "$D" "$base" verify --depth "$goal"
    python -u scripts/web_search.py "$D" "$src" "$out/warm$goal" --aux "$base/teacher.npz" \
        --radius 0.0001 | tee "$out/warm$goal.log"
    for arm in web warm; do
        run="$out/$arm$goal"
        if [[ -s "$run/selected.txt" ]]; then
            python -u scripts/squat_distill.py "$D" "$run" clone --depth "$goal" --use-cem | tee "$run-train.log"
        fi
    done
    python -u scripts/squat_distill.py "$D" "$base" clone --depth "$goal" | tee "$base.log"
    mkdir "$out/fade$goal"
    cp "$base/teacher.npz" "$out/fade$goal/"
    python -u scripts/squat_distill.py "$D" "$out/fade$goal" clone --depth "$goal" --fade "$ref" | tee "$out/fade$goal.log"
    python scripts/squat_distill.py "$D" "$out/fade$goal" midpoint --depth "$goal" | tee -a "$out/fade$goal.log"
done
python scripts/web_results.py "$out"
for goal in 40 60; do
    python scripts/web_results.py "$out" --video "$goal"
done
if [[ -f "$out/warm40/after.npz" && -f "$out/warm60/after.npz" ]]; then
    python scripts/web_results.py "$out" --arm warm
    python scripts/web_technique.py "$out"
    python scripts/web_results.py "$out" --arm warm --video 60
fi
