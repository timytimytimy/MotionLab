#!/usr/bin/env bash
# Run from model-training after sourcing the private env.sh.
set -euo pipefail
: "${D:?source the private env.sh first}"
export PYTHONPATH="$D/ppo:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
out=${1:?unused output directory required}
mkdir "$out"
node scripts/web_squat.mjs "$out/web.json"
python scripts/web_reference.py "$D" "$out/web.json" "$out/native" --native --depths 40 60 120 321
for g in 40 60 120 321; do
    plan="$out/plan$g.npz"
    student="$out/fit$g"
    python scripts/web_inverse.py "$D" "$out/check" "$out/native/native-35-$g.npz"
    if [[ "$g" == 60 ]]; then
        python scripts/web_force_gap.py "$out" 60
    fi
    python -u scripts/web_plan.py "$out" "$plan" --goal "$g" | tee "$out/plan$g.log"
    if ! grep -q ' 50 recovered$' "$out/plan$g.log"; then
        echo "Unverified plan at $g mm, no BC labels."
        continue
    fi
    python -u scripts/web_learn.py "$plan" "$student" | tee "$out/fit$g.log"
    python scripts/web_compare.py "$out" "$student" "$g"
done
