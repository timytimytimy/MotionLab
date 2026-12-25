# 复现 V92

从仓库根目录执行。需要 Node 24、Python OpenSim 4.6、MuJoCo 4.2、SciPy 和 NumPy。BASE 为装好依赖的 V91 工作树，提交 f2e62c76f8cd07761f5136f5d8449ad02e3c2fb5。OUT 为空目录绝对路径。RLU 指向 D12 使用的 RajagopalLaiUhlrich2023.osim，导入时校验文件摘要。

~~~bash
set -eu
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1
(cd "$BASE" && V89=1 V90=1 V91=1 bash experiments/v79/capture.sh "$OUT/old")
python experiments/v79/wrench.py "$OUT/old/all" >"$OUT/wrench"
python experiments/v92/probes.py "$RLU" "$OUT/old/all" "$OUT/native" >"$OUT/probes"
python experiments/v92/slack.py "$RLU"
python experiments/v92/disc.py "$OUT/old/all"
node experiments/v92/browser.mjs "$OUT/probes" >"$OUT/browser"
node experiments/v92/slack.mjs
node experiments/v92/lift.mjs
V89=1 V90=1 V91=1 V92=1 bash experiments/v79/capture.sh "$OUT/new"
python experiments/v92/compare.py "$OUT/old/all" "$OUT/new/all" "$OUT/native" "$OUT/browser"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
~~~

anchors.json 存放文献组均值和协议，不导入线上求解器。probes.py 读取 OpenSim 模型，tangents.py 根据两处绕行同时求切线，用起点速度投影计算伸髋力臂。对照组保留原生膝部绕行。slack 两份脚本按同一激活值比较原生曲线和生产 WASM 表。disc.py 以独立积分核对压力，lift.mjs 另测 70 kg 人体、20 和 100 kg 负荷，未与实测轨迹配准。

compare.py 对 V91 输出进行逐字段核验，另检查两侧三束力矩、正压中心、受拉反例和左髋路径。通过仅表示输出可复现。人体偏差见[验证报告](../../docs/V92.md)，不能通过修改阈值或最小化缺口数量处理。
