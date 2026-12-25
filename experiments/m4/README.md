# V72–V78 复算

在仓库根目录使用 Node 24、Python OpenSim 4.6、MuJoCo 4.2、NumPy、SciPy、ezc3d。可分环境运行。RLU 指向 RajagopalLaiUhlrich2023.osim，TL_MODEL 指向 MaleFullBodyModel_v2.0_OS4.osim。摘要由导入脚本核验。GroundLink 当地副本按受试者分别放在 S1、S2 目录。详见[结果和边界](../../docs/V72-78.md)。

```bash
set -eu
out=$(mktemp -d)
m=experiments/m4
export OPENBLAS_NUM_THREADS=1
git worktree add --detach "$out/v71" a0ec3d4bc64f0c0f8dec507bd3fd73a4cde879a3
ln -s "$PWD/node_modules" "$out/v71/node_modules"
mkdir -p "$out/v71/$m"
cp "$m/probe.mjs" "$out/v71/$m/"
capture_motion_trials() {
  for motion in squat bench deadlift sumo-deadlift elbow-demo
  do
    MOTION_IDS="$motion" node "$1"
  done
}
(
 cd "$out/v71"
 node "$m/probe.mjs" > "$out/old"
 node experiments/m3/ids.mjs > "$out/old.ids"
 CAPACITY=v70 capture_motion_trials experiments/m3/record.mjs > "$out/original"
 CAPACITY=size capture_motion_trials experiments/m3/record.mjs > "$out/prior"
)
python "$m/hip.py" "$RLU" "$out/old"
python "$m/envelope.py" "$out/old"
python "$m/thorax.py" "$TL_MODEL" "$out/extrinsic.json"
python "$m/cuts.py" "$out/old" "$out/extrinsic.json"
python "$m/tendon.py" "$TL_MODEL" "$out/series-material.json"
# 首轮消融仅有外源肌束。以 V71 的切面矩阵生成拆分表，表本身只依赖 OpenSim。
python "$m/fascicles.py" "$TL_MODEL" "$out/old" "$out/fascicles.json"
for f in extrinsic series-material fascicles
do
 cmp "$out/$f.json" "src/biomechanics/human/$f.json"
done
python experiments/m3/oracle.py "$RLU" "$out/prior" "$out/curve.json" "$out/pt" "$out/static.json"
node experiments/m3/ids.mjs > "$out/new.ids"
capture_motion_trials "$m/record.mjs" > "$out/new"
python "$m/compare.py" "$out/original" "$out/prior" "$out/new" "$out/old.ids" "$out/new.ids" "$out/pt"
python experiments/m1/mujoco_check.py "$out/new"
python "$m/ground_check.py" "$S1" "$S2"
for folder in "$S1" "$S2"
do
 python experiments/v59/plates.py "$folder" "$out"
 node experiments/v59/plates.mjs "$out"
done
node "$m/forward.mjs" "$out"
python "$m/forward.py" "$out"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
node "$m/worker.mjs" "$out"
npm run test:worker:mujoco
```

原始测力台数据和临时逐帧输出仅供本地使用。比较脚本按帧核对姿态与质量，按原解剖 ID 汇总拆分束。测试 Worker 在传统硬拉里故意注入一帧杠片悬空但承重的反例，应拒绝该帧。正向实验中 Python 自行更新反馈、握力状态和积分，检查各步力矩及 20 ms 采样点。基线超限时不把扰动响应作为有效个人预测。
