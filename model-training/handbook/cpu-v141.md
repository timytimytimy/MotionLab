# CPU 141 · 深蹲回放与策略采样

[开发优先级](squat-first.md) · [汇总页](cpu-v141/squat.html) · [数据](cpu-v141/summary.json) · [训练前总验收](pre-rl-review.md)

![两人六次深蹲的阶段时长、骨盆下降量与两脚冲量分配](cpu-v141/overview.svg)

## 真人动作与测力

按同一开发试次、重复和侧别联接 [CPU 18 光学分段](cpu-v18/proxy.csv)、[CPU 43 双力台](cpu-v43/plates.csv)、[CPU 57 骨盆重建](cpu-v57/rigid.csv)。六次均符合光学点数 n+1 与每侧测力点数 8n。n 为结束帧减开始帧。两端都有姿态，最后一个姿态没有后继测力窗口。复查力台编号、边界余量、力矩重构残差、左右冲量、均力和占比。汇总只能检查区间长度及量值一致性，不能独立排除设备时延。

第一条 S001 的第 1577 帧到第 2041 帧共 465 个姿态、每侧 3712 个测力点。第 1816 帧为髋标记最低点。下降 956 ms、起身 900 ms。左、右脚平均竖直力分别为 356.70、364.51 N，竖直冲量分别为 662.03、676.54 N·s。骨盆中心相对初始段下降 51.37 cm。骨盆下降量不用于判定达深。未核实外加载荷，六次仍只作开发对照。

[原始记录读取](../scripts/ground_trial.py)从旧重定向脚本分离，保留两份文件的散列、单位、采样率、左右与缺测检查。[分配力台](../scripts/plate_pair.py)与[回放](../scripts/squat_replay.py)共用同一次解码。每一侧用八个足部标记检查力台唯一归属。沿模型前、左、上方向表达三维向量。按以下方法核对力矩单位和原点。

1. 每个测力点将台心 O 的力矩平移到公共原点，得到 M₀ = Mₒ + O × F。用压力中心 C 和自由力矩 T 独立重算 C × F + T。位置由 mm 转为 m，力矩由 N·mm 转为 N·m。
2. 对 4 ms 内八组完整的力和原点力矩取均值，再平移到区间起点的光学标记 P，得到 Mₚ = mean(M₀) − P × mean(F)。窗口内 P 固定。避免将平均压力中心和平均力直接做叉积。
3. 显示同侧地面力对大转子、膝和踝标记中点产生的外力矩，页面选取沿左轴的分量，CSV 保存三个轴。大转子是皮肤标记。此处没有人体惯性项、各段重力和关节中心标定，不能当作净关节力矩或肌肉贡献。

## 运行

在仓库根目录，使用 Python 3.12、NumPy 2.3.5 与 SciPy 1.17.0。本轮核对了汇总数据和 SVG。汇总模式不需要 MuJoCo。生成页可在本机离线打开。

~~~bash
OUT="$(mktemp -d)"
python model-training/scripts/squat_replay.py "$OUT/public"
echo "$OUT/public/squat.html"
~~~

有开发文件时在同一环境安装 ezc3d 1.7.3。D0_GROUND 指向两个参与者目录的父目录。每个目录内保留原文件名。请在工作区外新建私有输出。脚本不下载数据。保留之前的数据许可与人员隔离要求。

~~~bash
# D0_GROUND/s001_20220513/s001_20220513_squat_2.c3d
# D0_GROUND/s002_20220520/s002_20220520_squat_1.c3d
OUT="$(mktemp -d)"
python model-training/scripts/squat_replay.py "$OUT/private" --ground "${D0_GROUND:?}"
echo "$OUT/private/squat.html"
~~~

原始模式重算分段和冲量，匹配归档后输出带 3D 标记连线、帧滑块、视角切换和力曲线的私有页面及 wrenches.csv。原始及衍生运动文件不得提交。已有的 CPU 135 交接包不能替代这两份输入。本轮环境没有这两份 C3D，未生成真人逐帧回放。

## 直接物理 PPO 的采样接口

[采样器](../scripts/squat_batch.py)接收现有 [Episode](../scripts/squat_transition.py)、冻结的通道名序列、Actor、Critic、NumPy 随机生成器和 GAE 的 λ。每次调用只收一个回合，不做优化。首选验证已有逐步姿态的 [438 路 Session](cpu-v99.md)。428 路的 [Probe](cpu-v132.md) 仍需适配，不能按宽度补列复用。

- 第一窗沿用重置激活，必须通过站姿等待检查，不能作策略样本。之后策略只读当前姿态、速度、激活、开始事件、目标深度与已达深度事件。首版前馈接口不含短历史。裁判逐步标定、时间戳、轨迹和力台信息不进入网络。
- Actor 返回对角正态分布的均值和对数标准差。保存原始采样和联合 log 概率，再由 sigmoid 转兴奋。新旧策略比值在同一原始样本上计算。Critic 返回单个状态价值。禁止将饱和后的兴奋直接代入正态密度。
- 成功、跌倒、支撑丢失和任务六秒期限按终止处理。外部预算截断只用最后观测的价值自举。GAE 与奖励势函数使用同一折扣。拒绝起点或出现物理异常时返回状态和步号，隔离整次回合。后续应同时统计这些失败，避免只报告有效回合。
- 合成 438 路测试走真实 Episode、Stream、Judge 和支撑规则。测试替身提供物理状态和合成深度。核对 53 个有效步的成功路径、跌倒、600 步超时、截断末态、概率、通道顺序、确定性和优势递推。不能拿合成参数配置真实环境。

本轮在 Bash 中执行以下 25 项针对性测试。Node 测试替身检查汇总切换、解析样例的力矩、切换视角和末帧。浏览器可执行文件缺失，尚无实际浏览器验证。SVG 已渲染检查。未重跑完整历史回归，未启动 RL。

~~~bash
cd model-training
export PYTHONPATH=scripts:tests
python -m unittest -v test_squat_batch test_squat_replay test_support_clock test_depth_samples \
  test_plate_pair.Plate.{test_map,test_moment} \
  test_squat_transition.Transitions.{test_window,test_missing_and_stale,test_alternation_and_cut,test_veto,test_drop,test_intermediate_peak}
~~~

下一步在真实动作中核验外力时序并估计各段惯性和重力项，报告残差后再算净力矩和募集。控制侧先用完整依赖复跑站立与浅蹲，单独核验足地和体表标定，再把同一版本的观测、兴奋、终止、恢复和批次送入冻结网络。保持正式训练禁令。
