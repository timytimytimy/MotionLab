# M1 / M7 可复现实验

从仓库根目录运行。需要 Node 24、现有 npm 依赖、Python OpenSim 4.6 和 Python MuJoCo 4.2.0。两个 Python 环境可分开。RLU 指向 RajagopalLaiUhlrich2023.osim，导入时核验仓库登记的文件摘要。临时文件保留全精度，约 200 MB。实验不向服务器上传个人轨迹。

```bash
set -eu
out=$(mktemp -d)
git worktree add --detach "$out/v68" 0e6c0eb
ln -s "$PWD/node_modules" "$out/v68/node_modules"
mkdir -p "$out/v68/experiments/m1"
cp experiments/m1/record.mjs "$out/v68/experiments/m1/"
record() {
  for motion in squat bench deadlift sumo-deadlift elbow-demo
  do
    MOTION_IDS="$motion" node experiments/m1/record.mjs
  done
}
(cd "$out/v68" && record) > "$out/old"
record > "$out/new"
for revision in old new
do
  node experiments/m1/paths.mjs < "$out/$revision" > "$out/$revision.paths"
  python experiments/m1/native_check.py "$RLU" "$out/$revision.paths"
  python experiments/m1/mujoco_check.py "$out/$revision"
done
python experiments/m1/compare.py "$out/old" "$out/new"
npm test
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
npm run test:worker:mujoco
```

按动作分进程降低峰值内存。两版使用同一份记录器。compare.py 的 before、after、new、recovered 各四列依次为支撑失败、力矩缺口、路径超界、握力超过 550 N。分位数只统计两侧都有数值的帧。M0 反例和任务改名见 tests/m1.test.mjs。独立校验的覆盖范围、误差和未通过项见 [实验记录](../../docs/M1-VALIDATION.md)。
