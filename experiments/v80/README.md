# V80 复现实验

依赖和模型校验见 [V79](../v79/README.md)。RLU 也可从 [OpenSim 模型主库](https://raw.githubusercontent.com/opensim-org/opensim-models/master/Models/Rajagopal/RajagopalLaiUhlrich2023.osim) 获取，SHA-256 须匹配 8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec。S1、S2 为 GroundLink 数据目录。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
echo "$out"
v=experiments/v80
npm ci
git worktree add --detach "$out/v79" 21b23d76c27923593ff8b28e441d96185607eab6
(cd "$out/v79" && npm ci && bash experiments/v79/capture.sh "$out/base")
python "$v/hip.py" "$RLU" "$out/base/deadlift"
python "$v/route.py" "$RLU" "$out/base/deadlift"
python "$v/grid.py" "$RLU" "$out/base/squat" > "$out/grid"
node "$v/grid.mjs" "$out/grid"
python "$v/sections.py" "$out/base/all"
python "$v/region.py" "$out/base/all"
python experiments/m4/ground_check.py "$S1" "$S2"
bash experiments/v79/capture.sh "$out/new"
for d in base new
do
 python experiments/v79/wrench.py "$out/$d/all" > "$out/$d/wrench"
done
python experiments/v79/classify.py "$out/new/all" > "$out/classes"
python "$v/compare.py" "$out/base/all" "$out/new/all"
node "$v/pair.mjs"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
node experiments/m4/forward.mjs "$out/new"
python experiments/m4/forward.py "$out/new"
node experiments/m4/worker.mjs "$out/new"
npm run test:worker:mujoco
```

[结果与边界](../../docs/V80.md)。临时输出不入库。
