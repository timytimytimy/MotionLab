#!/bin/bash
# One independent candidate. Inputs are a Web clip, never an initial pose.
set -euo pipefail
root=$1
stance=$2
style=$3
goal=$4
duration=$5
arms=$6
tag="$stance-$style-$goal.npz"
opts=(--trunk)
case "$arms" in
  reach) opts+=(--reach);;
  lift) opts+=(--lift-hands);;
  free) ;;
  *) exit 2;;
esac
stage() { echo "$(date +%s) $1"; }
# A personalized reference must also select the corresponding physical body.
if python - "$root/clip.json" <<'CHECK'
import json,sys
with open(sys.argv[1]) as f:
    sys.exit(0 if any("subject" in x for x in json.load(f)["clips"]) else 1)
CHECK
then
  export MOTIONLAB_WEB_BODY="$root/clip.json"
  unset GEOMETRY BC_SOURCE
fi
stage IK
python scripts/web_reference.py "$D" "$root/clip.json" "$root/native" --balance --aligned --gravity --smooth --upright --pelvis "${opts[@]}" --depths "$goal"
test -s "$root/native/$tag"
if [[ "${7:-physical}" == reference ]]; then
  stage reference
  exit 0
fi
stage inverse
python scripts/web_inverse.py "$D" "$root/check" "$root/native/$tag"
stage pressure
mkdir "$root/run"
python scripts/web_pressure.py "$root" "$root/run/native" --steps "$duration" --keep-original
test -s "$root/run/native/$tag"
stage retimed
python scripts/web_inverse.py "$D" "$root/run/check" "$root/run/native/$tag"
stage recruitment
python scripts/web_plan.py "$root/run" "$root/plan.npz" --style "$style" --stance "$stance" --goal "$goal" --finish --cone --segment --pressure --settle
reason=$(python - "$root/plan.npz" <<'CHECK'
import numpy as np,sys
with np.load(sys.argv[1]) as d:
    print(str(d["reason"]))
CHECK
)
if [[ "$reason" == timeout && -n "${GEOMETRY:-}" && -n "${BC_SOURCE:-}" ]]; then
  stage cem
  python scripts/lifters_recovery.py "$BC_SOURCE" - "$root/plan.npz" "$GEOMETRY" "$root/cem" --repair --expert --start "$duration"
  test -s "$root/cem/bc/verified.npz"
  mv "$root/cem/bc" "$root/bc"
  stage verified
  exit 0
fi
if [[ "$reason" != recovered ]]; then echo "physical plan failed $reason"; exit 1; fi
stage replay
python scripts/web_learn.py "$root/plan.npz" "$root/bc" --verify-only
stage verified
