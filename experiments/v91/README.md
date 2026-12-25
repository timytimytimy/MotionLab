# 复现 V91

从仓库根目录执行。需要 Node 24、Python OpenSim 4.6、MuJoCo、SciPy 和 NumPy。BASE 为另一个装好依赖的 V90 工作树，提交 93366386ff4bcb5f5144c6b1db00967760c2e797。OUT 为新的输出目录绝对路径。RLU 为 D12 使用的 RajagopalLaiUhlrich2023.osim。

~~~bash
set -eu
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1
(cd "$BASE" && V89=1 V90=1 bash experiments/v79/capture.sh "$OUT/old")
python experiments/v79/classify.py "$OUT/old/all" >"$OUT/causes"
python experiments/v79/certificate.py "$OUT/old/all"
python experiments/v91/mesh.py
python -W error::RuntimeWarning experiments/v91/pilot.py "$RLU" >"$OUT/native"
node experiments/v89/paths.mjs "$OUT/native"
python experiments/v91/held.py "$RLU" >"$OUT/held.mjs"
cmp "$OUT/held.mjs" experiments/v91/held.mjs
node experiments/v89/domain.mjs
node experiments/v91/sensitivity.mjs
V89=1 V90=1 V91=1 bash experiments/v79/capture.sh "$OUT/new"
python experiments/v91/compare.py "$OUT/old/all" "$OUT/new/all"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
~~~

V89、V90、V91 环境变量只增加审计字段。新旧输入要按动作、体型、预设、时间和关节点逐帧对齐。capture.sh 也执行 MuJoCo 全身合力核验。compare.py 再检查内部帧净力矩、两侧肩部支撑、椎间受压范围、肋骨增量守恒、足底力偶、组织力和激活上限。端点没有双侧差分，只检查已定义的约束。

pilot.py 从 OpenSim 提取附着点并计算切线弧长。大外展接近中立时，如果近端投影已在圆内，先验证路径向外离开再采用原路径。held.py 对原 D12 留出集只重算三条改变的肌腱，保留原误差门槛。sensitivity.mjs 仅对独立 Node 进程的路径模块做替换，未在运行时加入动作分支。数值一致性与生理学假设的范围见[验证报告](../../docs/V91.md)。
