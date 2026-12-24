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

## 联合实验 P0–P2

通过站点构建运行，保持单文件的已有离线边界。联合模式需要 WASM，不可用时留空。每个参数都进入请求键和快照。无横移、高杠 76 cm 或低杠 82 cm 时支持对应肩臂数据。

- P0 在杠心矢状投影处建立左右对称竖直弹簧。双手可以拉，上背限受压。双手的预载与弹性力、上背的弹性力合计 981 N。上背受压刚度默认 120 kN/m，每手 500 N/m。向下拉时上背反力可大于杠重。载荷按可调份额传到两侧肩胛，余量由胸廓支承。腰椎上方的总载荷始终只计一次杠重。忽略杠杆滚动、切向摩擦与左右偏心。手部等效刚度、肩胛表面份额以及接触点是辨识前的假设。
- P1 使用半径 0.1 m、高 0.3303 m 的圆柱一阶体积约束。三面分别有驱动和弹性顺应性，压力是体积约束乘子。主动上限为 4800、710、635 N，弹性系数为 1600、90、120 kN/m。环向力为整周广义量。腹直及斜肌控制量采用 0.05 + 0.2 倍环向驱动。未分别重建膈肌穹隆和盆底解剖纤维，也没有把屏气或呼吸容量当作实测输入。
- P2 将 WASM 的初始平衡和背伸扭矩送入小扰动三自由度方程。腰椎、胸椎和肩胛等效角为独立状态。杠心雅可比得到腰胸惯性耦合，肩胛通过弹性连接和上背接触参与载荷变化。胸腰屈曲改变腹腔容积，压力反作用到两个自由度。惯性、阻尼、弹性和背肌下降在胸腰的分配均为假设，详见 coupling.js。初始支撑点和 100 kg 对称负载固定。主编辑器保持原时序，独立面板用 2 ms RK4 前向积分。动作时刻的背肌主动项按初始容量缩放，维持需求用等效力矩重新平衡。肩胛角用于腕部匹配的 IK 采样和 WASM 重装配，解 33 束。下肢固定原姿势，用杠心位移更新支撑投影和肌肉募集。腿和肩的重新募集未反馈进入全身动力学，不能推断个体的自由动作轨迹或局部组织压力。

### 验证

运行 python experiments/squat/girdle.py . "$RMR" 生成九个偏移角的双杠位 IK。运行 python experiments/squat/reference.py . "$RMR" "$SPINE" 重建 coupled.json，随后执行 node experiments/squat/check-coupled.mjs。Python 用独立矩阵约束、原生 OpenSim 静态逆解与 SciPy DOP853 复算六组轨迹。两杠位各含预紧、下降 10% 并改变边界、下降 20% 三组。每组 161 点，每组 0 和 400 ms 两个姿态另外从头解 IK 及肌肉募集。肩部与维持姿势的参考固定在同一模型。阈值为角度、毫米、千帕、牛顿各 0.001 的轨迹绝对误差上限、单束 1 N 和缓存对直解 0.05 N。验证同模型实现与收敛性，生理有效性仍需人体压力和接触力标定。
