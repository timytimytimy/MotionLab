# 复现 V89

在仓库根目录运行。需要 Node 24、Python OpenSim 4.6、MuJoCo、SciPy、NumPy 和两份已安装依赖的工作树。BASE 是 V88 提交 9eebee64e642ac2ee7c97c72a28a86937b8e1c7b，RLU 指向 D12 使用的 RajagopalLaiUhlrich2023.osim，OUT 为新的绝对目录。完整逐帧数据留在 OUT。

~~~sh
set -eu
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1
(cd "$BASE" && V88=1 bash experiments/v79/capture.sh "$OUT/old")
python experiments/v79/wrench.py "$OUT/old/all"
python experiments/v89/thorax.py "$OUT/old/all"
python experiments/v88/dynamometry.py "$RLU"
python experiments/v89/hip.py "$RLU" > "$OUT/hip"
python experiments/v89/pelvis.py
python experiments/v89/pilot.py "$RLU" > "$OUT/pilot"
node experiments/v89/freeze.mjs "$BASE" "$OUT/old" > "$OUT/maps"
python experiments/v89/capsule.py "$OUT/maps"
python experiments/v89/screen.py "$OUT/maps"
python experiments/v89/relaxed.py "$OUT/maps" > "$OUT/lp"
node experiments/v89/paths.mjs "$OUT/pilot"
node experiments/v89/domain.mjs
V89=1 bash experiments/v79/capture.sh "$OUT/new"
python experiments/v89/compare.py "$OUT/old/all" "$OUT/new/all"
python experiments/v89/audit.py "$OUT/lp" "$OUT/old/all" "$OUT/new/all"
python experiments/v79/classify.py "$OUT/new/all" > "$OUT/classes"
node experiments/v88/science.mjs
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
~~~

原生 OpenSim 提供姿态、附着点、路径与肌腱肌纤维曲线。pilot 在 Python 中给前两路径点间的距离加入圆柱切线和弧长修正，差分计算力臂。它没有把绕行体写回 .osim 文件。MuJoCo 用给定运动学和外接触独立反演节段惯性，不负责预测肩袖肌力。compare 对照实际 WASM 求解，只有内点用于中心差分。

freeze 只取 V88 肩部超界帧。capsule 锁定肌力和握力，采用统一参考尺寸筛查。screen 固定已实现的力矩，考察沿杠方向的内力。relaxed 改为原目标力矩，允许手掌两端接触及绕杆扭转，不约束腕部、历史激活和疲劳。用外接多面体放宽力锥，用最大可能的轴向等效储备放宽支撑。可行只表示有待复核。audit 用原帧键与最终解交叉核对。

针对 V89 新出现的警告，按整段历史分别关闭手部重分配、关节囊求解储备、胸廓分区。脚本仅在独立 Node 进程中临时替换对应表达式，不改变工作树。每条输出保留 61 帧，按 i 从零开始定位。

~~~sh
for m in hands passive ribs; do
  V89=1 MOTION_IDS=bench CASE=long,diff node experiments/v89/isolate.mjs "$m" > "$OUT/$m-bench"
  V89=1 MOTION_IDS=sumo-deadlift CASE=long,low node experiments/v89/isolate.mjs "$m" > "$OUT/$m-sumo"
done
~~~

[方法、结果与证据边界](../../docs/V89.md)
