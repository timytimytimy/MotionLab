# 复现 V90 肩部重建

从 V90 仓库根目录执行，需要 Node 24、Python OpenSim 4.6、MuJoCo、SciPy 和 NumPy。BASE 是另一个装好依赖的 V89 工作树（7bc6301c6f455ec923c580bc30c2873242ba6a7b）。OUT 是空目录的绝对路径。RLU 指向 D12 使用的 RajagopalLaiUhlrich2023.osim，仅导出 M3 资产时需要。

~~~sh
set -eu
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1
(cd "$BASE" && V89=1 bash experiments/v79/capture.sh "$OUT/old")
python experiments/m3/curves.py "$RLU" "$OUT"
cmp "$OUT/cuff.json" src/biomechanics/human/cuff.json
python experiments/v90/opensim_check.py "$BASE" > "$OUT/stations"
python experiments/v90/opensim_check.py "$BASE" --no-wrap > "$OUT/unwrapped"
python experiments/v90/mesh.py
node experiments/v90/freeze.mjs "$BASE" "$OUT/old" > "$OUT/maps"
python experiments/v90/screen.py "$OUT/maps"
node experiments/v90/paths.mjs "$OUT/stations"
V89=1 V90=1 bash experiments/v79/capture.sh "$OUT/new"
python experiments/v90/compare.py "$OUT/old/all" "$OUT/new/all"
node experiments/v90/grip.mjs
node experiments/v88/science.mjs
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
~~~

原生检查直接读仓库中的 bench.osim.gz。关闭绕行仅改变临时副本。screen.py 在 V89 失败集保留原始肌力盒、总杠铃载荷和宽松接触条件，仅替换肩袖坐标映射。线性规划通过只代表尚不能排除解。compare.py 再用完整动态结果逐帧验证，MuJoCo 使用相同运动学和手部载荷，独立计算节段惯性与截面力矩。端点没有双侧差分，只参与引擎平衡及全身合力核验。

grip.mjs 用论文给定的体格均值、6RM 和握距目标预测内力，另做一遍输入群体平均比例的敏感性试验。图 4 的底部读数仅用于外力与力臂的分解。两次回放都要求杠铃六维平衡。详见 [结果和限制](../../docs/V90.md)。
