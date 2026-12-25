# MotionLab 自主深蹲训练手册

2026-12-25 · 研究路线 W0–W4 · [原理、文献和对照设计](MUSCLE-CONTROL.md)

**第一目标**是在物理模拟器中，给一个站稳的人体发送一次开始指令，让它不依赖动作示范，自行蹲到指定深度、重新站稳。第二目标是同一策略在上背承受 20 kg 等效载荷时也能完成。随后才考察自由杠铃及肌力改变。这个顺序能区分运动控制失败、人体本身达不到目标和杠铃接触失败。

本手册接替旧文档中不同技术路线的排期。W0 提供可运行的上游命令与[检查脚本](../experiments/muscle-control/w0_check.py)，W1–W4 是待开发的接口、训练方案与测试，不存在一键自主深蹲命令。目前仅在无 GPU 环境做过清单及合成日志测试。研究代码独立于已发布的 V92。

## 0　开机前的决定

| 事项 | 本轮选择 | 什么时候停下 |
| --- | --- | --- |
| 研究目标 | 先做一人、一体型、双侧对称、双脚固定站位、一次重复。脚靠物理接触维持，不焊接。起始已站稳，暂不出架 | 不能稳定站立时先修复初态，禁用额外根节点推力 |
| 技术栈 | PyTorch + mjlab + MuJoCo Warp，MyoFullBody 关闭手指、354 路兴奋。世界模型用于训练，正式评估只运行策略和物理引擎 | 不混用 JAX 的 MuscleMimic PPO 权重、MS-Human-700 或 50 Hz 快速配置 |
| 计算资源 | 单张独占 RTX 5090 32 GB，备选 4090 24 GB，8–16 vCPU、64 GB RAM、150 GB 持久盘，Linux x86_64。首轮按小时、2 小时封顶，云平台单设到期关机 | 先确认驱动、数据资格、网络、持久盘与关机规则。训练脚本退出不代表云账单停止 |
| 连接 | 优先可授权的网页终端或已接入的远程执行环境，独立非 root 账户，可撤销、限时。项目目录有写权限，代码只读拉取即可 | 先验证会话内能运行命令。不要在聊天中发送密码、私钥、带令牌的 URL 或 HF token。单独提供公网 IP 不保证可连接 |
| 必需网络 | GitHub 及子模块、Hugging Face 及文件存储、PyPI 和依赖下载。容器内 nvidia-smi 可见真卡 | 下载被阻断时先在有授权的环境准备相同版本，未完成数据准备先不开 GPU |

**数据使用边界。** 本轮按个人非商业研究设计。[KIT 数据页](https://huggingface.co/datasets/amathislab/musclemimic-retargeted)要求登录并同意条款，限制商业使用，包括用其训练的模型和方法，禁止未经授权再分发数据及衍生文件。[权重卡](https://huggingface.co/Beanpow/muscle-supermimic)还注明手臂和手部模型来源的非商业限制。先用本人账号核实权重文件能否下载。不要把数据、权重、原始回放、密钥或缓存提交到 MotionLab。未来商用需另行澄清人体资产、训练数据和模型授权，独立维护来源记录。访问未获批时可以先做自有数据转换、奖励单测和环境接口，跳过的基准不得记为通过。

**版本证据。** 上游 [d629c12](https://github.com/kaibohex/muscle-supermimic/tree/d629c12fa18fafaa53cce051408e44c922f56bd7) 的 pyproject 和 uv.lock 固定 mjlab 1.6.0、musclemimic-models 1.0.6、Torch 2.14.1、MuJoCo 和 MuJoCo Warp 3.11.0，锁中包含 CUDA runtime 13.0.96。按 [NVIDIA 兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) 预选 R580 或更新的兼容驱动，仍以实际 CUDA、Warp 编译为准。不要在锁定环境里单独升级 torch。

## 1　W0 复现原模型

### 1.1 准备文件，可以在 CPU 机器进行

以下在同一 Bash 会话运行。假定工作目录位于持久盘，已有 MotionLab 检出目录，安装了 Git、uv 和 Python 3.12。两仓库并列。每次新开终端要恢复目录与环境变量。首次拉取若子模块失败，先修复网络和权限。

~~~bash
set -euo pipefail
export ROOT="$PWD"
export CHECK="$ROOT/MotionLab/experiments/muscle-control/w0_check.py"
test -f "$CHECK"
git clone https://github.com/kaibohex/muscle-supermimic.git
cd "$ROOT/muscle-supermimic"
git checkout --detach d629c12fa18fafaa53cce051408e44c922f56bd7
git submodule update --init --recursive
python3 "$CHECK" lists
uv sync --frozen --python 3.12
uv run --frozen python -V
uvx --from huggingface_hub hf auth login
uvx --from huggingface_hub hf download amathislab/musclemimic-retargeted \
  --repo-type dataset --include 'MyoFullBody/gmr/KIT/*' --local-dir data/musclemimic
export REL=myofullbody/kit_n4096_euler_sgc100/model_016000.pt
uvx --from huggingface_hub hf download Beanpow/muscle-supermimic "$REL" --local-dir weights
mkdir -p data/myofullbody
cp data/musclemimic/MyoFullBody/gmr/KIT/314/walking_medium08_poses.npz data/myofullbody/walk.npz
export RUN="$ROOT/runs/w0-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
uv run --frozen python "$CHECK" assets | tee "$RUN/assets.json"
git submodule status > "$RUN/submodules.txt"
sha256sum uv.lock data/musclemimic/kit_kinesis_*.txt > "$RUN/inputs.sha256"
uv run --frozen pytest -q 2>&1 | tee "$RUN/tests.log"
~~~

**过关。** lists 读取上游两个清单，核对 972/108、无重复无交叉。assets 进一步检查 1080 个本地 NPZ、必要字段、qpos 有限值和权重文件，输出本地指纹。指纹仅用于复现，不证明下载源可信。仅加载可信来源文件，因上游会反序列化完整检查点。记录 HF 下载修订号并在后续使用 hf download 的 --revision 固定。若 403，先检查同一账号是否获批。若权重不可用，另行计划从头训练跟踪器，不更换为来源不明的文件。

**避免误诊。** [数据格式说明](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/docs/motion_data.md)指出历史缓存的左膝耦合旋转符号与 1.0.6 不同。导入独立关节后由当前模型重建耦合关节，不能逐列回写所有旧 qpos。避免把这个差异解释为真实左右失衡。

### 1.2 GPU 首次开机

在上一节目录和变量有效的前提下执行。CPU 准备和 GPU 分机时，迁移授权允许的输入及记录，在 GPU 环境重新 uv sync，勿复制跨机器虚拟环境。分别计时下载、编译、评估和训练。云平台的 2 小时停机计时从开机算起。

~~~bash
nvidia-smi | tee "$RUN/gpu.txt"
df -h . | tee "$RUN/disk.txt"
uv run --frozen python - <<'PY'
import torch, mujoco, warp as wp
print(torch.__version__, torch.version.cuda, mujoco.__version__)
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))
print((torch.ones(32,32,device="cuda") @ torch.ones(32,32,device="cuda")).mean().item())
wp.init()
assert wp.is_cuda_available()
PY
export TASK=Mjlab-SuperMimic-Flat-MyoFullBody
uv run --frozen ms-eval --task "$TASK" --device cuda:0 \
  --checkpoint "weights/$REL" --motion-file data/musclemimic/kit_kinesis_test.txt \
  --action-noise 0 --record "$RUN/kit.npz" 2>&1 | tee "$RUN/eval.log"
uv run --frozen python "$CHECK" eval "$RUN/eval.log" "$RUN/kit.npz"
~~~

**参考值。** 模型卡在 108 条留出动作上报告 Warp 平均归一化回报 0.903，失败 0。W0 工程初筛设为回报偏差 ≤0.02、失败 ≤2、100 Hz、354 维激活且数值有限，记录差异再判断是否能作正式复现。0.903 是跟踪回报。原作者在较早提交上加载过该权重。若新提交偏差大，先在独立检出目录复核模型卡所列 913d0a5、求解器和设备，不用调松终止阈值。不要选用名称相近的无 sgc100 的 12000 步旧档，作者记录该次训练后来梯度爆炸。

### 1.3 验证训练链路

只在评估通过且剩余租期允许时执行。此处从随机初始化开始短跑，验证反传、保存和重新加载。不会微调上一步权重。默认 100 Hz，世界模型独训 500 轮，再更新策略 100 轮。减少并行度节约显存。可选 GNU timeout 限制进程，最长 45 分钟。新会话保证 RUN 唯一。

~~~bash
export NAME="w0_$(date -u +%Y%m%dT%H%M%SZ)"
timeout 45m uv run --frozen train "$TASK" \
  --env.commands.motion.motion-file data/musclemimic/kit_kinesis_train.txt \
  --env.scene.num-envs 1024 --agent.buffer-steps 500 --agent.pi-batch 2048 \
  --agent.seed 42 --agent.run-name "$NAME" --agent.max-iterations 600 \
  --agent.save-interval 300 --agent.log-interval 50 2>&1 | tee "$RUN/train.log"
mapfile -t FILES < <(find logs/rsl_rl -path "*$NAME*/train_log.csv")
test "${#FILES[@]}" -eq 1
export OUT="$(dirname "${FILES[0]}")"
uv run --frozen python "$CHECK" smoke "$OUT/train_log.csv"
test -s "$OUT/model_000600.pt"
uv run --frozen ms-eval --task "$TASK" --device cuda:0 \
  --checkpoint "$OUT/model_000600.pt" --motion-file data/musclemimic/kit_kinesis_test.txt \
  2>&1 | tee "$RUN/reload.log"
~~~

**通过标准。** 600 轮完整结束、预热后有非零有限 Actor 梯度、无 nonfinite、物理与想象回报有限、最终档能重载。短跑新模型不要求达到预训练档分数。若超时，检查最后 iteration、设备和编译日志。若显存不足先降 pi-batch 至 1024、并行环境 512，再减 wm-batch 并记为新配置。若脚本找不到唯一目录，以 train.log 打印的真实路径核实，不能取其他实验的最后一档。检查持久盘已有 RUN、训练目录和权重指纹，关停计费资源。

## 2　开发展开顺序

从此处开始需要开发。每个变更单独提交，在 MotionLab 的 experiments/muscle-control 下维护适配器、测试及上游补丁。用新的实验目录保存结果，禁止直接覆盖原权重。通过以下每一步才进入下一步。

| 工单 | 要交付的代码和数据 | 验收 |
| --- | --- | --- |
| 01 身体接口 | 导出独立关节名、顺序、轴向、范围、肌腱与执行器表、最大力、激活常数、左右映射、质量、惯量、接触对、控制频率。保存 XML 和映射摘要 | 不依赖索引猜测。重力下足底接触正常，双侧小脉冲使对应关节力矩方向符合当前力臂 |
| 02 数据 | 生成 squat_manifest、重定向 NPZ、与原始轨迹对齐的回放及质检报告 | 先过 3–5 次，再按人扩展。数据来源、动作深度和单位可追溯 |
| 03 站立与模仿 | 生成可保存、可恢复的站姿状态，训练能完成徒手深蹲的跟踪教师 | 不扶持站稳 2 秒。3–5 个调试示范逐个跟踪至锁定，再评估未见样本 |
| 04 无参考任务 | 新任务注册、独立重置、反馈与目标、可微奖励、独立硬判定器、回放采样、Critic | 删除参考文件后冷启动，随机发令等待，完成单次下蹲与回升 |
| 05 等效载荷 | 人体加入上背质量及惯量，模型显式接收载荷，重采物理数据 | 0/5/10/20 kg 课程，留出 15 kg。允许卡在更低重量，先诊断原因 |
| 06 自由杠 | 独立刚体、持杠、滑移、脱离、丢杠及手背分力 | 物理检查通过，独立记录是否有握持辅助 |
| 07 干预 | 固定策略、配对模拟、独立反力验证、失败分布 | 复现不同肌力下的结果，允许零效应或失败。未验证的人体效应仅称模拟预测 |

### 2.1 先把人体当作可测试的环境

- **兴奋 u** 是网络输出的 354 个 [0,1] 指令。**激活 a** 是有时间延迟的内部状态。肌肉力还依赖长度、速度和被动张力。动作重放时要保存 a、上一步 u、接触与积分器所需状态，不能用关节角代替整份快照。
- **力臂**是肌肉力转换成力矩的带符号系数，随姿态变化。先用固定姿态测力矩，再做自由运动。对左右股外侧肌、股直肌、臀大肌、比目鱼肌、腘绳肌分别做脉冲。股直肌跨髋，不能把它视为纯膝伸执行器。核对肌肉力经力臂所得力矩与引擎执行器广义力，单位统一为 m、s、kg、N、N·m、rad。
- **可达性**先用关节限位和足底约束解逆运动学；再在关键姿态核查外力矩需求与可用肌力矩。单独检查踝背屈、深屈髋、脊柱和持杠时肩外旋。若姿态不可行，先改目标或补人体模型。禁止按动作放大最大肌力、关闭自碰撞或添加隐形关节电机。
- 记录每只脚接触力、压力中心、人杠合成质心、滑动与穿透。静止阶段对照总重，运动中检查净外冲量与总动量变化。不要强迫动态杠铃每一帧都在足中上方。若脊柱自由度或腹压机制缺失，禁用节段负荷和腹压结论。

### 2.2 数据最低路径

KIT 只做复现。两个清单文件名均没有显式 squat，不能假设覆盖了目标。优先核查 [Zenodo 18399031](https://zenodo.org/records/18399031) 的参与者信息包和 02_marker_based_data.zip（约 654 MB）。页面列出 21 名男性体育专业学生、120 Hz 光学 C3D 和 30 Hz 双机视频，包含深蹲。先查包内标签、授权和试次，不能把人数视为有效深蹲数，也不能当重杠或肌电证据。若标志点不足，采用有授权的自录标定视频或动作捕捉。负重外观另查 [BigThree100](https://digital-media-lab.uni-bremen.de/BigThree100/) 的视频与腕部 IMU。

1. 记录 subject、session、rep、source、license、fps、坐标系、标定、总负重、杠位、脚位及缺失标志。先按人冻结 train/val/test，同一人的镜像、不同重量、重复和相邻帧放同组。调试重复留在训练集。
2. C3D 先读单位与坐标轴，排查短缺口、左右互换、时间漂移，按骨性标志拟合体段比例。首轮固定参考人体，目标坐标按体段映射，解带关节限制、双足接触、速度连续性的逆运动学。若用 SMPL-H 再走 GMR-Fit。原始 C3D 不能直接作为 KIT NPZ 输入。
3. 单次重复保留起止站稳段。输出 canonical NPZ 的 fps、root_pos[T,3]、root_quat[T,4]（wxyz）、joint_pos[T,J] 与 joint_names[J]。采用上游根坐标变换，四元数符号连续，按名映射。100 Hz 与 50 Hz 分开重采样，重新计算速度。检查一帧正向运动学往返，不能容忍膝屈伸符号翻转。
4. 比对髋、膝、踝、肩、足跟和足尖的原始与重建轨迹。统计支撑期脚滑、足底穿透、关节限位时间、深度和躯干角误差。首轮将脚滑超过 2 cm 或持续穿透超过 1 cm 的片段送人工复核，最终按重复测量噪声校准。上肢姿态与深蹲类型不一致要分组，不能凭空给徒手示范添加杠铃真值。

### 2.3 先跟踪再自主

上游目录相对 src/muscle_supermimic。以 tasks/tracking 为参照新建任务，避免改坏 W0。rl/supermimic/networks.py 定义世界模型、编码器和解码器，runner.py 中检查 _wm_rollout、_wm_err、_imag_step、_reward_term、_critic_input、sample_valid_starts、policy_update、collect、save/load。训练和模拟器使用同一份可微物理量定义，另写独立的成功判定器。

**跟踪教师。** 先直接评估 W0 权重在深蹲参考上的零样本表现。载入匹配的 pi、wm 和归一化统计，用新优化器、步数和空缓冲开始迁移，打印迁移与重建的参数清单。更换奖励或输入时重建 Critic。先采集站立、小幅屈伸、完整动作及失败窗口，先训世界模型，再开 Actor 更新。不能把原生 resume 当作任务切换。上游保存的训练计数、优化器和分桶状态会影响新实验。初始站姿由肌肉主动维持，训练早期可用阶段快照，最终从独立站姿开始。

**自主策略。** 复用已学深蹲的解码器。新建任务编码器，输入开始事件、期望深度、已达深度、姿态速度与约 100 ms 的历史，MLP 256→256→32，最后 tanh。把 32 维码和身体观测送入共享解码器得到 354 路兴奋。无须固定每个隐变量的解剖含义。对同一目标比较冻结解码器、解冻末层和全量微调。冻结时禁止截断经过解码器的梯度。任务 Critic 重新初始化，移除示范相关的特权输入。所有任务观测均须能在测试时获得。

**防止隐性作弊。** 从缓冲采样物理快照及短历史，取消按动作帧编号选目标、重置或结束。删除参考文件，随机打乱虚设帧号仍应得到同样输出。检查起始等待 0.3–1.5 s、发令后不同速度和轻微扰动。仅训练时允许局部起身重置。测试时禁止姿势回写、教师、参考误差、计时节拍、未来杠路和测试肌力标签。

### 2.4 奖励与模型训练的首轮配置

先保持 W0 的 100 Hz，2 ms × 5 子步。调试 1024 个环境、世界模型窗口 8 步、想象长度 32 步、策略批量 2048。每次模型更新先沿用 10 批×2048 窗口，超显存时依次降批量。建议新编码器和价值网络学习率 2e-4，迁移层从 1e-5 起，世界模型从 1e-4 起。记录每轮物理步数。超参均待实测。先复现后单独评估 50 Hz 快速版，不能直接把控制频率减半并沿用旧模型。

| 状态 | 硬判定和学习信号 | 常见错误 |
| --- | --- | --- |
| 等待 | 双足接触、无辅助站稳，收到指令前维持姿态 | 提前下蹲或靠关节限位卡住 |
| 下降 | 逐步增加双侧深度，髋膝代理点与视频标定。先从浅蹲开始 | 折腰骗高度、脚滑、脚跟离地 |
| 到底 | 两侧均达标后触发一次 +2，锁存已达深度，回升时不重置 | 原地抖动刷分、软门槛慢慢累积 |
| 回升锁定 | 直立、低速、足底稳定持续 0.5 s 才计成功 +8 | 半蹲、跳起、踏步或依赖支撑 |
| 失败 | 跌倒或丢杠 −5，严重穿透、数值异常、超时分别留档。首轮发令后限 6 s | 把超时全部当作成功或把数值错误当自然力竭 |

离散分数用于验收及 PPO 对照。BPTT 使用可微的深度裕量、回升进度、稳定性和接触代理，达深记忆用最大完成度而非逐步累加。按维度平均肌肉代价、按秒积分。记录软回报与硬成功率是否背离。重新计算 Critic 裁剪范围，含负奖励时不能沿用只允许非负回报的假设。对照 γ=0.99 与 0.997。模型预热先用 500 轮，之后仅在留出多步误差和接触预测稳定时开放策略更新。每轮循环为物理采样、更新动力学、冻结模型参数做短期反传、拟合价值、物理回测。

**评估节奏。** 每 50 轮记录损失和梯度，间隔 250 轮保存，间隔 500 轮固定 20 个验证初态。按真实模拟器成功率选档，同分再看脚滑、接触异常和稳定性。连续 3 次达到 18/20 且没有物理违规再加深或加重。连续三次无改善时优先定位首个失效阶段，先查模型误差和奖励漏洞再改超参。出现非有限值、异常能量、接触溢出立即停该轮，保存首个坏帧与前后状态。

## 3　从承重到自由杠铃

**W2 等效载荷。** 先选固定高杠位置，建独立的固定载荷刚体或按平行轴定理合并质量、质心及惯量。分别编译各质量的物理环境，初期每批固定一个重量，防止改了观测却没改物理。静止时加 20 kg，双足合计垂直地面反力均值应增加约 196 N（重力加速度 9.81 m/s²）。复核轴向和弯矩。新世界模型输入显式加入质量、载荷位置和惯量，新增输入列零初始化。新旧样本混合，先覆盖起身和失败状态，再开放策略训练。只凭固定质量模型无法评估滚杠和手部承重。

**W3 自由杠。** 使用独立六自由度刚体及分布合理的杠片惯量。先做杠铃单体自由落体、静置与摩擦试验，再做持杠站立、浅蹲、完整动作。杠铃位姿、速度、手背接触、冲量和相对滑移进入状态与回放；更新世界模型输入、输出、损失、镜像映射和渲染。加入新输出后不得按整档覆盖网络。检查手和上背合力能解释杠加速度，人杠总动量变化吻合外冲量。关闭手指时，软连接辅助、掌部代理与真实握持分组。不能稳定持杠则留在 W2，另开握持研究。

**世界模型可信度。** 分别在下降、底部反向、粘滞点和接触变化上检查 100 Hz 的 1/8/16/32 步误差。沿肌群方向微扰第一步兴奋，固定后续动作，用 MuJoCo 中短时回报差分和模型梯度内积比较方向，详见[原设计](MUSCLE-CONTROL.md)。若模型回报上升、物理成功率却下降，优先把 H 减半、追加分歧大的样本。仍有问题时保留最好的物理检查点，改用直接物理 PPO。PPO 需给确定性策略另加随机分布、保存实际采样的原始动作和 log_prob，不能对已裁剪兴奋直接套高斯概率。

## 4　冻结盲测与交付

1. **冻结后再开测试集。** 保存 actor、归一化、XML、参数、控制频率、代码版本及种子。3 个训练种子，每个条件每个种子 100 个独立站姿和发令组合。首轮目标为每个种子在指定载荷下自主成功 ≥90/100，分别报告二项区间及所有失败。独立模拟初态不等于独立真人。若只跑一个种子，标为探索结果。
2. **股四扰动。** 在可稳定完成的轻载和能力边界附近，成对重放 100/90/80/70/60% 主动能力，另设完全相同的零干预重复。先固定肌长与速度，抽测 0/0.5/1 激活下的曲线，确保只改主动增益、被动力不变。分别测双侧股肌和包含股直肌的组。若当前后端无法分离主动与被动，先实现并交叉验证干预，不发布因果结论。
3. **结果。** 主指标是起身前 200 ms 髋减肩的平均垂直速度差及整体失败率，另报躯干前倾、杠路、膝髋净力矩、足底反力与共同激活。无法起身的试次保留在总失败率中。对照无扰动波动，报告配对差与区间。模型可能改用其他动作或直接失败，不用“臀先起”选模型。
4. **回到 MotionLab。** 导出逐帧 time_s、qpos、qvel、excitation、activation、肌腱力、地面和杠铃接触、净力矩、事件、失败原因、坐标轴及单位。无法可靠分解主动与被动力时分别标记缺失。对齐 V92 的同轨迹同外载净力矩，避免重复计力。仅在授权允许范围内离线回放。未经测力台、肌电及真实扰动数据独立验证，不给个体安全重量或受伤风险结论。

## 5　用量、恢复和每次汇报

| 轮次 | 建议上限 | 结束时必须有的证据 |
| --- | --- | --- |
| W0 | 首租 1 卡 × 2 h，含开机与编译 | 设备记录、KIT 分数、训练日志、重新载入结果或具体阻塞 |
| W1 | 先做单种子 2 h 试验，代码与数据准备在 CPU 完成 | 徒手是否站稳、跟踪与无参考结果、失败相位和吞吐 |
| W2 | 先在 5 kg 做短测，达标后分批追加 | 各载荷的物理验证、成功率和每次达标卡时 |
| W3/W4 | 根据前轮实测吞吐再排，不预购长租 | 自由杠辅助分类、冻结干预、3 种子对照 |

各项是花费上限或决策点，不保证在该时间内收敛。经济性按卡时×实际单价加持久盘和流量结算，按达到相同物理成功率比较。训练吞吐应同时报物理控制步/s、物理子步/s、想象步/s，不能相加。冷启动、世界模型训练、策略反传和评估分别计时。

每次保存 run_id、git SHA 和差异、解析配置、数据清单摘要、随机状态、模型与优化器、步数、峰值显存、训练和评估日志。只在受控持久盘保存受限内容。保留 latest、最佳验证和上个稳定档。恢复时检测网络形状、执行器顺序、归一化、时间步及优化器；未保存缓冲与模拟器快照时重新采集预热，标为非逐步复现。记录从旧档恢复后追加的更新次数，避免把累计时长误当新预算。

每轮汇报四项即可。完成了哪一关、实际花了多少卡时、哪类失败最多、下一轮只改哪个因素。
