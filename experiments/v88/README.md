# 复现 V88

使用 Node 24、Python OpenSim 4.6、MuJoCo、SciPy 和 NumPy。在仓库根目录运行。RLU 指向与 D12 相同的 RajagopalLaiUhlrich2023.osim，导入时核对 SHA256。BASE 是另一个已安装依赖的 V87 工作树，OUT 使用独立的绝对路径。全量中间记录不提交。

~~~sh
set -eu
mkdir -p "$OUT"
(cd "$BASE" && bash experiments/v79/capture.sh "$OUT/old")
python experiments/v88/anatomy.py
python experiments/v88/guide.py
python experiments/v88/dynamometry.py "$RLU"
python experiments/v88/brim.py "$RLU" "$OUT/old/squat" > "$OUT/brim"
node experiments/v88/brim.mjs "$OUT/brim"
python experiments/v88/torque.py "$RLU"
python experiments/v88/held.py "$RLU" > "$OUT/held.mjs"
diff experiments/v88/held.mjs "$OUT/held.mjs"
node experiments/d12/check.mjs
python experiments/v88/ribs.py "$OUT/old/all"
V88=1 bash experiments/v79/capture.sh "$OUT/new"
python experiments/v88/compare.py "$OUT/old/all" "$OUT/new/all"
python experiments/v79/classify.py "$OUT/new/all" > "$OUT/classes"
node experiments/v88/science.mjs
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
~~~

brim 和 held 只修改临时 OpenSim 模型。held 保留原测试姿态及体型，重算髂肌与腰大肌。diagnose、path、pose、full、inspect 用于检查路径、肩部起止点和分力。ribs 在 V87 部分解中抽取 137 帧做固定接触下的方案筛查。compare 使用独立的 MuJoCo 牛顿欧拉反演和矩阵最小范数解，跳过没有双侧差分的端点。分区复核只验证既定接触下的力矩可行性，关节盂支撑单列。Worker 对照会主动输入一帧悬空承重，预期被拒绝。

[模型定义、研究来源、完整结果及局限](../../docs/V88.md)
