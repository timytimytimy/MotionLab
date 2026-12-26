# Web 徒手参考动作接入

首轮验证的是 Web 运动学数据能否通过训练人体的几何筛查、进入预训练策略和 PPO 更新。数据只供模仿。禁止将 IK 帧当成含完整肌肉和接触状态的重置快照，禁止逐帧赋值驱动仿真。

## 数据来源和边界

- Node 入口读取 Web 人体骨长、质量和足部参数，独立实现对称下肢公式，避免依赖浏览器与 Three.js。用旧高杠和低杠存档的 202 帧复算膝角和小腿前倾角，容差 0.00001°。一致性检查不覆盖人体力学精度。
- 去掉杠铃和握姿，采用静态矢状面重心投影位于踝前 45 mm 的假设，手臂质量按自然下垂简化，计算躯干倾角先验。输出不含实测力、逐肌肉控制、动态平衡保证。训练人体沿用原上肢初始姿态，混合参考另叠加真人上身相对运动。
- 五组站姿采用 280/15、280/30、400/15、400/30、520/15，单位为 mm 和度。Web 宽度按踝计，训练人体按跟骨计，仅转移相对矢状面位移与角度。五档小腿目标 31/33/35/37/39° 配不同节奏，未分离姿势与节奏的贡献。各组生成重心下降 40/80/120/321 mm 四档。321 mm 代表本项目的重心目标，未验证比赛深度。
- 在原生 438 路人体上用既有站姿轨迹作初值，拟合髋膝位移、倾角和重心，重算膝关节耦合。按 100 Hz 验证全部关节范围、跟骨相对位移不超过 1 mm、足部旋转误差不超过 0.5°、重心下降偏差不超过 1 mm。三次样条使 5 条轨迹的髋屈越界，逐帧重新求解完整 IK 后 100 条合计 22,100 帧通过。三项最大误差为 0.2261 mm、0.0421° 和 0.0463 mm。未验证加速度连续性或动态可行性。
- 联调用 28 cm / 15°，小腿参数 35°，40 mm 目标。真人参考组使用已有真人动作派生的站姿参考，混合组用 Web 下肢及骨盆配真人上肢。每组加载同一份 800 步策略，重复种子 7 和 2×64 次新物理决策。只在任务终止时重置。关噪后统一用真人参考评估，仍有目标输入。该对照只能验证数据通路。

## 复跑

从 model-training 目录在 Bash 运行。需私有包、主线的 squat_sampling 及其依赖，输出路径须未使用。参考轨迹与策略权重只保存在本机。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
out=$(mktemp -d "$D/web-squat-repeat.XXXXXX")
node --test tests/web_squat.test.mjs
python -m unittest test_web_reference
node scripts/web_squat.mjs "$out/web.json"
python scripts/web_reference.py "$D" "$out/web.json" "$out/references"
python -u scripts/web_policy.py "$D" "$out/references/280-15-35-40.npz" "$out/smoke" > "$out/smoke.log"
python scripts/web_reference_view.py "$out/references" "$out/smoke/human.npz" "$out/reference.mp4"
```

后续在相同目标下比较多条轨迹，独立随机化节奏与小腿角。几何通过的轨迹还要做逆动力学、募集和肌肉前向复核，才能作为独立的动作标签或状态来源。

## 本地短训结果

|训练参考|训练决策|两次更新的联合 KL|评估终止|制动 / 回升|
|---|---:|---|---|---|
|真人派生|128|0.018005 / 0.018053|940 ms 摔倒|无 / 0 mm|
|Web 下肢与真人上身|128|0.018002 / 0.018069|940 ms 摔倒|无 / 0 mm|

四次 PPO 更新的旧动作对数概率重算误差均为零。输入产生了不同的策略梯度，但没有观察到自主制动、回升或持续站立。单种子单条 Web 参考不足以判断合成数据能否提高训练效率。

## 在分阶段主实验中加入 Web 引导

使用 [分阶段 PPO 入口](../scripts/squat_sampling.py) 和同一个 C 组策略。原有 A/B/C/D、物理求解、训练步长和快照无需改动。沿用原实验的 natural reset 及已验证物理快照。将坐标重定向到原本的 165-0 参考只表示与原参考兼容，不把自然站姿实测为这个数值。

- `web_reference.py --main` 取 Web 28 cm / 15° 下五种矢状面运动模式，在原 165-0 站姿参考上重解 40 mm IK。通过后才加入候选池。保持真人人体上身参考，按相对时相同步。原 100 条轨迹不能直接当成 100 个主干初态。
- `--web-pool` 为新回合选择模板。下降前段、上升中段先用 Web，下降后段、站立先用真人，各起点分别交替。池内按种子打乱后轮换，使用与肌肉噪声分离的随机源。按片长换算新回合的参考相位。PPO 更新时保持当前回合的同一参考。只有目标观测和模仿项读取示范，策略继续输出全部 438 路兴奋。
- `--no-reference-eval` 额外从自然站立开始一次确定性评估。把当前观测和初始基准中的两个 277 维目标都设为归一化器的均值，跳过模仿项。目标始终是本轮固定的 40 mm，不验证任意深度指令。原来的两条带真人参考评估仍然保留。
- `--fade-reference` 是独立的训练变量。前 25% 保留参考，新回合无参考的概率在 25% 至 75% 之间线性增到 100%，最后 25% 新回合全部无参考。该逻辑只在重置时执行，短预算可能没有足够重置。配对比较时两组同时开启或同时关闭，本次联调关闭。
- 不加选项沿用原流程。评估成功仍须达深、恢复并连续保持原稳定条件 500 ms。回升前未达深、继承初速度、失去支持或结束时摔倒都不能报告为完整蹲起。

以下命令从 model-training 目录的 Bash 执行。对照复用相同的物理状态库，使用不同输出目录。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
work=$(mktemp -d "$D/web-main.XXXXXX")
node scripts/web_squat.mjs "$work/source.json"
python scripts/web_reference.py "$D" "$work/source.json" "$work/pool" --main
python scripts/squat_bank.py "$D" "$work/bank"
python -u scripts/squat_sampling.py "$D" "$work/control" "$work/bank" C --seed 7 --batch 64 --updates 2 --no-reference-eval > "$work/control.log"
python -u scripts/squat_sampling.py "$D" "$work/guided" "$work/bank" C --seed 7 --batch 64 --updates 2 --web-pool "$work/pool" --no-reference-eval > "$work/guided.log"
```

### 主干 C 组联调结果

两组各 128 步，单种子 7，从 300 ms 的同一下降快照开始。Web 组实际只采到 165-0-35-40 一个模板，参考从第 70 帧启动，对照从第 75 帧启动。四次更新旧动作对数概率重算误差均为 0。两组训练和三类评估分别核对过初始坐标和激活完全一致。未启用训练期撤除参考，未验证多模板长训。

|关噪评估|原 C 组|C 加 Web|
|---|---|---|
|真人参考，站立开始|1.44 s 摔倒，支撑回升 0 mm|1.44 s 摔倒，支撑回升 0 mm|
|真人参考，下降 61.69 mm 接手|1.27 s 摔倒，支撑回升 33.51 mm|1.27 s 摔倒，支撑回升 33.67 mm|
|无动作参考，站立开始|1.92 s 摔倒，支撑回升 11.38 mm|2.03 s 摔倒，支撑回升 7.45 mm|

同一起点未续训策略带参考接手可回升 33.69 mm。训练噪声下两组首次回升均在第 64 步首次更新前，反转深度都小于 40 mm。Web 组无参考评估中一次反转发生在约 14 mm，另一次发生在约 229 mm，均不算在目标附近受控制动。不能把存活时间、局部反转或带噪下落差异解释成学会蹲起。后续应分别比较固定种子下有无 Web、训练期有无撤除参考，独立统计 40 mm 附近受控制动和锁定成功率。
