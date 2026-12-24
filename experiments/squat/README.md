# C8.2 深蹲上身复核

在仓库根执行 npm ci、npm run build、node scripts/check-squat.mjs、node experiments/squat/check.mjs 和 npm test。前者从站点发行包加载 Worker，后者将未打包的同一 WASM 求解器和 Python 输出逐项比较。误差门限为双侧躯干合计 0.001 N、驱动 1e-6、单侧肩束与肩反力 0.05 N。样本为 path.csv 和 edge.csv 共 80 个躯干条件，shoulder.csv 和 extra.csv 共 72 个肩臂条件，包含重复姿态及边界点。高低杠各三种手力的底部另做完整原生回代。24.525 N 每手上托在参考握姿下未解决，单列为缺解测试。

浏览器加载原生 OpenSim 4.6 和 Clarabel。躯干锁定非腰椎自由度，按身体局部坐标旋转重力，使用每个体段的质心施力。刚性杠的静力与同点等效力一致。对固定相对姿态，诱导加速度和反力对外载仿射，Worker 先用 WASM 建立坐标轴单位载荷响应，再按实际角度、腹压和手力合成。肩部每次重解约束优化。姿势或重力参考系变化要重建系数。无模型支持时横移和非参考握距的肩部不出值。低杠站立 12 kPa 下腹肌驱动由 0.18 平滑过渡至 0.15。主动张力、肌电与杠背接触压力各有不同含义。

复现 Python 使用 3.12，安装 experiments/scapula/requirements.txt 和 pandas。RMR 版本见 vendor/opensim/NOTICE.txt。SPINE 为 Pose2Sim 0.10.51 wheel 中 Model_Pose2Sim_muscles_flex.osim 的绝对路径。模型 XML 来自该文件，去除可视附件和非躯干肌群，保留作者及文献。基础版动态扰动单独回放 Python 结果，不从静态求解推断人体稳定性。

```sh
D=experiments/squat
node $D/export.mjs . > "$D/squat.json"
node $D/arms.mjs . > "$D/arms.json"
python $D/generate.py . "$RMR" "$SPINE"
python $D/table.py "$SPINE"
python $D/edge.py "$SPINE"
python $D/arm.py . "$RMR"
python $D/extra.py . "$RMR"
python $D/experiment.py "$SPINE"
python $D/report.py
```
