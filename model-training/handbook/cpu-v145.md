# CPU 145 · 肩胛接触与连续站立

[进度](../PROGRESS.md) · [上一轮](cpu-v144.md) · [开发验收](pre-rl-review.md)

在 438 路徒手人体上，加入单向接触的**实验版本**第一次用肌肉反馈连续站满 1.5 秒。两档步长均为 150/150 窗稳定。冻结的随机策略两次都在 113 ms 触发右膝越界。接触做功存在异常，所以本版只供复核，不替换默认环境，不作为正式训练或个人受力数据。

![同一个反馈算法下，改变接触和步长](cpu-v145/standing.svg)

## 先复现再隔离

原人体放开胸锁、肩锁各轴后，保留的是与上臂抬举有关的虚拟反旋转。肩带供体 shoulder.osim 有 ScapulothoracicJoint 和 AC 点约束，现有 22 路移植只取肌肉，未移入供体的骨运动几何。宿主的 torso_geom_13 与双侧 scapula 网格的 contype、conaffinity 均为零，也没有显式碰撞配对。旧检查只能在相交时终止。

[原始拒绝指令重放](../scripts/rib_compare.py)使用 CPU 144 的两条实际动作前缀，各 5×438，每个动作保持 10 ms。原始起点和重算肩带起点各用自己对应的指令。所有对照均保留相同骨面穿越拦截、足地、重力和关节域检查。

- [重算肩带，全量指令](cpu-v145/girdle-bare-0.5-all.json)在 46 ms 穿越。以起点处对右侧五轴力臂非零的 19 路为一组，[只保留这组残差](cpu-v145/girdle-bare-0.5-only.json)在 46.5 ms 穿越，[只去掉这组残差](cpu-v145/girdle-bare-0.5-omit.json)到 50 ms 仍有 8.23 mm 右侧间距。其余肌肉保持对应起始兴奋，关节全部自由。结论只限这条动作前缀。
- [原始起点](cpu-v145/source-bare-0.5-all.json)在 42 ms 穿越。两条原始拒绝记录都能独立验证右侧相交三角面。

## 接触是怎样实现的

[CPU 70](cpu-v70.md) 已验证整块凸包在正常起点也会相交。沿用三角面 BVH 最近点。每侧用八种原联动姿势中的最小骨间距作为**几何假设**，左 5.07006505 mm、右 5.02982892 mm，未用本次动作或力矩拟合间距。此值不能解释为实测软组织厚度。[供体配准](cpu-v22.md)和文献中的肩胸椭球也不能直接贴到当前骨架。

[实验接口](../scripts/rib_native.py)只生成最近点处一行无摩擦法向接触，沿用两侧几何相同的 solref、solimp，交给 [MuJoCo 的 mj_addContact 和约束接口](https://mujoco.readthedocs.io/en/3.6.0/APIreference/APIfunctions.html#mj-addcontact)。保留[现有约化膝动力学](../scripts/trc_reduced.py)的非线性求根和原生 mj_constraintUpdate。逆动力学复核重新生成几何、速度与接触，再执行 mj_inverseSkip，防止普通逆解清掉额外接触。未另写碰撞冲量求解器。以两侧点雅可比复核力方向、法向速度和根六轴内部作用抵消，拒绝负压力及额外切向力。无接触路径继续用原逆解。

| 同一指令，50 ms 窗口 | 首次右侧接触 ms | 最小右间距 mm | 右峰值 N | 结果 |
|---|---:|---:|---:|---|
| [原始 0.5](cpu-v145/source-native-0.5-all.json) | 26.5 | 2.42 | 65.22 | 完成 |
| [原始 0.25](cpu-v145/source-native-0.25-all.json) | 26.75 | 2.56 | 65.39 | 完成 |
| [肩带 0.5](cpu-v145/girdle-native-0.5-all.json) | 33.5 | 2.05 | 54.29 | 完成 |
| [肩带 0.25](cpu-v145/girdle-native-0.25-all.json) | 33.75 | 2.25 | 54.32 | 完成 |

四组竖直动量误差峰值小于 0.0011 N·s，足滑移小于 0.27 mm。上述反力随接触模型变化，仅供数值对照。单一最近点会切换，未模拟胸壁分布压力。

## 可控性和策略分别考查

[反馈对照](../scripts/stand_regulate.py)固定使用 CPU 144 的 girdle 合成起点。从起点的 84 轴力臂与最大等长肌力形成 84×438 近似力矩矩阵，各轴除以绝对贡献总和。每 10 ms 用起始角减当前角和 40 ms 速度预测，再除以活动范围。复用 [Clarabel 有界募集](../scripts/muscle_qp.py)，在跟随归一化目标与偏离初始兴奋之间取折中。40 ms 来自既有站姿反馈。控制器仅发出肌肉兴奋，实际张力仍由肌纤维、肌腱与激活动力学计算。这个局部近似不用于报告人体肌肉分工。

| 同一算法 | 连续稳定 | 最小骨间距 | 峰值足滑 | 终点 |
|---|---:|---:|---:|---|
| [无肩胸接触 0.5 ms](cpu-v145/feedback-0.5-bare.json) | 170 ms | 0 | 0.016 mm | 173.5 ms 左肩胛相交 |
| [原生接触 0.5 ms](cpu-v145/feedback-0.5-native.json) | 1,500 ms | 2.88 mm | 0.162 mm | 时间截断 |
| [原生接触 0.25 ms](cpu-v145/feedback-0.25-native.json) | 1,500 ms | 2.79 mm | 0.306 mm | 时间截断 |

时间截断本身不算站稳。另查 150 个完整窗口全部 stable，锁定计数为 150。两档都达到站立条件，但接触侧别和轨迹并不收敛到完全一致。0.5 ms 下右侧最小间距 6.84 mm，0.25 ms 下只有 2.79 mm。没有证明双侧负荷分配可靠。

[冻结检查](../scripts/stand_sample.py)在实验环境重新创建种子 7 的 SB3 PPO，两个起点各采 16 步，各含两个独立 80 ms 时间截断。两批都复核自举、有限优势和回报、策略参数不变，并按保存的指令重放，逐个比对动作前的观测与终止类型。这两批仅用于接口验证。策略会随观测改变动作，与固定输入复现分开。两种起点在独立弹性对照也各完成 16 步冻结重放。[四份缓冲区检查](cpu-v145/batches.json)保留动作差、起点和有限回报摘要，不比较收益。

[连续 150 窗上限](../scripts/rib_long.py)不拼接短片。冻结采样时[原始](cpu-v145/source-sample.json)和[肩带](cpu-v145/girdle-sample.json)均在 113 ms 触发右膝越界。冻结均值动作在[原始](cpu-v145/source-mean.json)下 219 ms 左肩锁轴越界，在[肩带](cpu-v145/girdle-mean.json)下 605 ms 右膝越界。膝的多项报错含同一主轴及其从属量，不据此立多个修复任务。

## 接触做功复核

[独立重放](../scripts/rib_work.py)不重新求控制，在新重置上按原样施加 150 次保存的动作，每个 100 Hz 观测与原始 float32 向量逐值一致。对接触对做两次功估计，第一列用步前法向速度乘以步长，第二列用相邻网格间距之差。正号表示对人体骨架做功。

| 版本 | 速度积分 J | 间距积分 J | 势能变化 J | 做功与储能之和 J |
|---|---:|---:|---:|---:|
| [原生 0.5 ms](cpu-v145/feedback-0.5-native-power.json) | +0.03312 | +0.03623 | 未定义 | 未判定 |
| [原生 0.25 ms](cpu-v145/feedback-0.25-native-power.json) | +0.04855 | +0.05273 | 未定义 | 未判定 |
| [弹性 0.5 ms](cpu-v145/feedback-0.5-elastic.json) | −0.04082 | −0.03728 | +0.03901 | +0.00173 |
| [弹性 0.25 ms](cpu-v145/feedback-0.25-elastic.json) | −0.12017 | −0.11567 | +0.11789 | +0.00223 |

原生版正净功主要出现在 200–400 ms。以 0.5 ms 为例，100–200 ms 接触吸收约 0.021 J，随后两个 100 ms 窗口分别释放约 0.042 和 0.015 J。接触法向力非负和根部内力抵消不能保证被动性。两种积分方向一致，步长减半仍有正功，不能用该版作为被动组织受力基准。两条轨迹各自闭环，不能把差值单独归因于积分误差。

[独立弹性对照](../scripts/rib_elastic.py)用同样的几何起点和单向法向，改用储能可核算的压缩层。压缩量为间距不足部分，势能为压缩量平方乘以 k/2，力为 k 乘以压缩量。通过 mj_applyFT 在两个骨面上施加等大反向作用，根六轴需抵消。此项仅模拟内部被动组织，不是策略输出。没有将其与原生法向约束叠加。[DAS3 论文附录 B](https://pmc.ncbi.nlm.nih.gov/articles/PMC4068297/)采用双点和椭球势能，本实验只借用其中 20 kN/m 系数数量级作独立敏感性对照。距离、作用点和力律均不同，不能等同于原公式或人体标定。[另一个 DSEM 实现](https://doi.org/10.1007/s10439-025-03915-8)也采用胸廓面与肩胛点接触，不能直接替换宿主网格。

弹性版本 0.5 ms 下连续 150 窗稳定，0.25 ms 下全程有效、前 146 窗稳定，最后 4 窗未达标。[用保存的状态复算](cpu-v145/endpoints.json)，1.46、1.47、1.50 s 躯干角速度依次为 0.490、0.502、0.537 rad/s。1.47 s 的端点已超过 0.5 rad/s，随后三个窗口起点也超限。端点不能代替窗内峰值，第一处未通过窗口的具体触发子步尚未保存。两档都存在显式加载再积分导致的正能量差，暂不把弹性版升为默认。

下一步在相同指令上比较接触力与储能，先定位速度、位置和法向切换的贡献。右膝先看主轴与从属坐标、探索前后真实肌肉力矩。固定反馈能控制的姿势不再反复搜索，不把未训练策略失败本身当作人体结构缺陷。

## 复现

已跑 53 个原生与任务回归，加上两个势能和轨迹复核测试。快照在接触已起效时跨窗口恢复，下一窗观测、反力记录和奖励一致。普通环境拒绝加载实验快照。私有数据、动作及影片留在仓库外。按[本机配置](../LOCAL_CODEX.md)设置环境，并使用新的临时目录。

```bash
python scripts/rib_review.py handbook/cpu-v145
python -m unittest test_rib_native test_trc_reduced test_stand_balance
python scripts/stand_sample.py "$O/bare145"
python scripts/rib_compare.py "$O/bare145" "$O/paired145"
python scripts/stand_sample.py "$O/native145" --native-rib
python scripts/stand_sample.py "$O/elastic145" --elastic
python scripts/rib_batches.py "$O/bare145" "$O/native145" "$O/elastic145" "$O/batches.json"
python scripts/rib_long.py "$O/long145"
python scripts/stand_regulate.py "$O/control145" --ms 0.5 --bare
python scripts/stand_regulate.py "$O/control145"
python scripts/rib_work.py "$O/control145" --ms 0.5
python scripts/rib_work.py "$O/control145" --ms 0.25
python scripts/stand_regulate.py "$O/control145" --elastic
python scripts/rib_endpoint.py "$O/control145" "$O/endpoints.json"
python scripts/rib_movie.py "$O/bare145" "$O/film145"
```

首行只需标准库。第一组冻结采样应重现两条拒绝前缀，若环境差异导致前缀不同，不能声称复现同一动作。影片依赖 FFmpeg、Pillow 和中文字体，可指定 SQUAT_FONT 与 SQUAT_FONT_INDEX。