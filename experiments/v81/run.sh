set -eu
mkdir -p "$2"
for m in squat bench deadlift sumo-deadlift elbow-demo;do
 node experiments/v81/frames.mjs "$1" "$m" "$3" >"$2/$m" &
done
wait
cat "$2"/{squat,bench,deadlift,sumo-deadlift,elbow-demo} >"$2/all"
wc -l "$2"/all
test "$(wc -l <"$2/all")" = 6222
