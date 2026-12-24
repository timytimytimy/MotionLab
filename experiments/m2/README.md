# M2 复现

仓库根目录，Node 24、Python OpenSim 4.6、NumPy 和 MuJoCo 4.2。允许分开使用 Python 环境。RLU 指向 RajagopalLaiUhlrich2023.osim，导入时核验摘要。先生成原生参照，再运行浏览器同源求解器。模型文件原件保持不变。

```bash
set -eu
out=$(mktemp -d)
git worktree add --detach "$out/v69" bcd7c32
ln -s "$PWD/node_modules" "$out/v69/node_modules"
record() {
  for motion in squat bench deadlift sumo-deadlift elbow-demo
  do
    MOTION_IDS="$motion" node experiments/m1/record.mjs
  done
}
(cd "$out/v69" && record > "$out/old" && node experiments/m1/paths.mjs < "$out/old" > "$out/old.paths")
m=experiments/m2
python "$m/compile.py" "$RLU" "$out/geometry.json"
python "$m/offsets.py" "$RLU" > "$out/offsets.json"
python "$m/arcs.py" "$RLU" > "$out/arcs.json"
python "$m/work.py" "$RLU"
python "$m/unseen.py" > "$out/random.paths"
for run in old random
do
  d="$out/$run"
  python "$m/reference.py" "$RLU" "$d.paths" "$d.raw"
  python "$m/reference.py" "$RLU" "$d.paths" "$d.front" --anterior
  python "$m/derivative.py" "$RLU" "$d.paths" "$d.fd"
  node "$m/eval.mjs" < "$d.raw" > "$d.error"
done
python "$m/report.py" "$out/old."{error,raw,front,fd}
python "$m/unseen_check.py" "$out/random."{error,raw,front,fd}
record > "$out/new"
node "$m/tempo.mjs"
python experiments/m1/compare.py "$out/old" "$out/new"
python experiments/m1/mujoco_check.py "$out/new"
python "$m/audit.py" "$out/old" "$out/new"
python "$m/weighted.py" "$out/new" "$out/old."{error,raw,front,fd}
grep '^{"id":"elbow-demo"' "$out/new" | node experiments/m1/paths.mjs > "$out/elbow"
python "$m/elbow.py" "$RLU" "$out/elbow"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
npm run test:worker:mujoco
```

参考数据按同一组体型和姿势生成。M1 导出的左腿对应 forces 的前 40 列，镜像到原生右腿。每行的键包含动作、档案、预设、帧号。不要把 M2 的旧版对照输入替换为新结果。补充反例可用 `MOTION_IDS=deadlift CASE=long,legacy node experiments/m2/gaps.mjs`。脚本仅打印仍有力矩缺口或失败的样本。
