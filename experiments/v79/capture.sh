set -eu
out=$1
mkdir -p "$out"
node experiments/m3/ids.mjs >"$out/ids"
for m in squat bench deadlift sumo-deadlift elbow-demo;do MOTION_IDS=$m node experiments/v79/record.mjs >"$out/$m" 2>"$out/$m.log" & done
wait
for m in squat bench deadlift sumo-deadlift elbow-demo;do test -s "$out/$m";done
wc -l "$out"/*
cat "$out"/{squat,bench,deadlift,sumo-deadlift,elbow-demo} >"$out/all"
test "$(wc -l <"$out/all")" = 6222
python experiments/m1/mujoco_check.py "$out/all"
