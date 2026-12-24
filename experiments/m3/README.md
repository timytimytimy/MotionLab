# M3 / M7 复核

在仓库根目录执行，Node 24，Python OpenSim 4.6、NumPy、SciPy、MuJoCo 4.2。允许切换 Python 环境。RLU 指向 RajagopalLaiUhlrich2023.osim，导入时核验摘要。肩部模型取自仓库。分动作启动进程释放缓存，输出仅作本地诊断。至少预留 1 GB 临时空间。

```bash
set -eu
m=experiments/m3
out=$(mktemp -d)
git worktree add --detach "$out/v70" c8ac1f051885823cd1353b87686a51ace771b933
ln -s "$PWD/node_modules" "$out/v70/node_modules"
mkdir -p "$out/v70/$m"
cp "$m"/{peak,ids}.mjs "$out/v70/$m/"
capture() {
  for motion in squat bench deadlift sumo-deadlift elbow-demo
  do
    MOTION_IDS="$motion" node "$1"
  done
}
(cd "$out/v70" && node "$m/peak.mjs" > "$out/old.peak" && node "$m/ids.mjs" > "$out/old.ids" && capture experiments/m1/record.mjs > "$out/old")
python experiments/m1/mujoco_check.py "$out/old"
python "$m/transfer.py" "$RLU" "$out/old"
python "$m/peak.py" "$RLU" "$out/old.peak"
python "$m/oracle.py" "$RLU" "$out/old" "$out/tendon-curve.json" "$out/pt" "$out/static.json"
python "$m/dynamic.py" "$RLU" "$out/dynamic.json"
python "$m/curves.py" "$RLU" "$out"
python "$m/elbow_range.py" "$RLU" "$out/elbow-range.json"
for f in cuff velocity
do
  cmp "$out/$f.json" "src/biomechanics/human/$f.json"
done
for f in tendon-curve elbow-range
do
  cmp "$out/$f.json" "src/biomechanics/human/leg/$f.json"
done
# 可选，用 Zig 0.13.0 重建随包分发的 WASM
# ZIG=/path/to/zig sh native/tissue/build.sh
node "$m/check.mjs" "$out/static.json"
node "$m/check.mjs" "$out/dynamic.json"
node "$m/peak.mjs" > "$out/new.peak"
node "$m/ids.mjs" > "$out/new.ids"
CAPACITY=v70 WEIGHTING=volume capture "$m/record.mjs" > "$out/new"
CAPACITY=size WEIGHTING=volume capture "$m/record.mjs" > "$out/size"
MOTION_IDS=squat CASE=long,left WEIGHTING=activation node "$m/record.mjs" > "$out/equal"
python "$m/compare.py" "$out/old" "$out/new" "$out/old.ids" "$out/new.ids" "$out/pt" --reference
python "$m/compare.py" "$out/old" "$out/size" "$out/old.ids" "$out/new.ids" "$out/pt"
python experiments/m1/mujoco_check.py "$out/new"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
npm run test:worker:mujoco
```

记录中 l/r 顺序为等效髌腱比、力矩转移误差、髌腱力、股外侧肌力、股外侧肌 F0、屈膝轴目标、激活、肌腱应变、被动张力、股四头肌张力和、髌股反力估计、该侧最大纤维平衡残差、四条胫骨侧力臂。单位采用 SI。i 从 0 开始。每帧记录完整 forces 和刚体参数，两版必须分别按 ids 映射。case、motion 过滤仅用于实验调度。
