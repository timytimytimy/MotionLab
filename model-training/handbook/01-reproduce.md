# W0 · 复现预训练模型

[本机复验](w0-local.md) 已校验全部 1,080 条、605,686 帧和预训练档。原版 972/108 划分按动作留出，受试者目录全部重叠。GPU 复现和 600 轮短跑仍单独验收。

**[CPU 20 闭环](cpu-v20.md)**　五条授权训练动作的原生 CPU 与世界模型一秒闭环可运行。固定 1.0.6，旧缓存不作为从属关节真值。目录核对、留出评估和短跑须分别验收。

**[CPU 19 单样本复核](cpu-v19.md)**　授权与文件可读已确认。保持上游复现输入，独立记录投影前后分歧。KIT 全库、108 条留出评估和短跑待做。

**[CPU 18 核查](cpu-v18.md)**　公开检查点哈希及网络前向已核验。仅 KIT 路径匹配，未复现跟踪。

[总设计与路线图](../README.md) · 下一步 [W1a 力量举数据与冷启动](02-data.md)

**目标**　从可信权重跑通跟踪、训练、保存和重载。

**路线**　确认数据许可和持久盘 → 核查 KIT → 单卡无噪声评估 → 600 轮短跑 → 复载

在 [路线与证据](evidence.md) 中查看速度和算力对照。本章只执行 PyTorch 100 Hz 跟踪基线。先在 CPU 环境准备文件，拿到许可、权限与资产后再开 GPU。

**W0 复现。** 从 [Beanpow 检查点](https://huggingface.co/Beanpow/muscle-supermimic) 的 MyoFullBody 跟踪模型开始，先按保存配置复现 KIT 留出评估。上游保存代码包括 wm、pi、critic、cfg，实际下载后逐项验键，并检查控制频率、手指开关、执行器顺序、归一化和输入字段。不能假定发布档是 50 Hz 快速版。研究对照中的 MuscleMimic 的 JAX PPO 权重不能直接载入本章的 PyTorch 编解码器，可单独作教师。若权重不匹配，按原配置复现或训练对应网络，禁止静默跳过缺失层。

## 开机前的决定

| 事项 | 本轮选择 | 什么时候停下 |
| --- | --- | --- |
| 研究目标 | 先做一人、一体型、双侧对称、双脚固定站位、一次重复。脚靠物理接触维持，不焊接。起始已站稳，不模拟出架 | 不能稳定站立时先修复初态，禁用额外根节点推力 |
| 技术栈 | PyTorch + mjlab + MuJoCo Warp，MyoFullBody 关闭手指、354 路兴奋。世界模型用于训练，正式评估只运行策略和物理引擎 | 不混用 JAX 的 MuscleMimic PPO 权重、MS-Human-700 或 50 Hz 快速配置 |
| 计算资源 | 单张独占 RTX 5090 32 GB，备选 4090 24 GB，8–16 vCPU、64 GB RAM、150 GB 持久盘，Linux x86_64。首轮按小时、2 小时封顶，云平台单设到期关机 | 先确认驱动、数据资格、网络、持久盘与关机规则。训练脚本退出不代表云账单停止 |
| 连接 | 优先可授权的网页终端或已接入的远程执行环境，独立非 root 账户，可撤销、限时。项目目录有写权限，代码只读拉取即可 | 先验证会话内能运行命令。不要在聊天中发送密码、私钥、带令牌的 URL 或 HF token。单独提供公网 IP 不保证可连接 |
| 必需网络 | GitHub 及子模块、Hugging Face 及文件存储、PyPI 和依赖下载。容器内 nvidia-smi 可见真卡 | 下载被阻断时先在有授权的环境准备相同版本，未完成数据准备先不开 GPU |

**数据使用边界。** 本轮按个人非商业研究设计。[KIT 数据页](https://huggingface.co/datasets/amathislab/musclemimic-retargeted)要求登录并同意条款，限制商业使用，包括用其训练的模型和方法，禁止未经授权再分发数据及衍生文件。[权重卡](https://huggingface.co/Beanpow/muscle-supermimic)还注明手臂和手部模型来源的非商业限制。先用本人账号核实权重文件能否下载。不要把数据、权重、原始回放、密钥或缓存提交到 MotionLab。未来商用需另行澄清人体资产、训练数据和模型授权，独立维护来源记录。访问未获批时可以先做自有数据转换、奖励单测和环境接口，跳过的基准不得记为通过。

**版本证据。** 上游 [d629c12](https://github.com/kaibohex/muscle-supermimic/tree/d629c12fa18fafaa53cce051408e44c922f56bd7) 的 pyproject 和 uv.lock 固定 mjlab 1.6.0、musclemimic-models 1.0.6、Torch 2.14.1、MuJoCo 和 MuJoCo Warp 3.11.0，锁中包含 CUDA runtime 13.0.96。按 [NVIDIA 兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) 预选 R580 或更新的兼容驱动，仍以实际 CUDA、Warp 编译为准。不要在锁定环境里单独升级 torch。

**实查。** 上游 [训练清单](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/data/musclemimic/kit_kinesis_train.txt) 与 [测试清单](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/data/musclemimic/kit_kinesis_test.txt) 共有 972/108 条，路径不相交，但两侧各 21 个受试者目录全部重叠。W0 保留该划分，仅报告未见片段。目录统计不能代替真实身份核验。公开 [KIT 条款](https://huggingface.co/datasets/amathislab/musclemimic-retargeted) 与[权重说明](https://huggingface.co/Beanpow/muscle-supermimic)分别管理，分开记录代码、人体、样本和权重授权。

## 三项容易混淆的验收

| 要证明的能力 | 最小证据 | 仍未证明的部分 |
| --- | --- | --- |
| 跟踪复现 | 1.2 的 108 条完整回放、日志、设备与权重指纹 | 不能推出自主深蹲，也没有验证预训练 WM 可迁移 |
| 短训练与推理重载 | 1.3 通过全部训练检查，最后一个档能重新运行评估 | [ms-eval](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/tasks/tracking/scripts/evaluate.py) 传入 actor-only 选项。[runner.load](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/rl/supermimic/runner.py) 加载 pi 后即返回，未恢复 WM、Critic 或优化器 |
| 断点续训 | 同任务独立进程完整加载，再追加一个更新并检查计数、学习率和梯度 | 缓冲、模拟状态或随机流缺失时只能称为续训，不能声称逐步复现 |

前两项是 W0 的放行条件。第三项在首次长训前单独验收。W1c 改任务时只迁移形状和字段都兼容的参数，逐项列出缺失和多余键，禁止将短跑新档覆盖原权重。若预训练档只能恢复策略，记录为“仅策略迁移”，重新采样预热 WM，再做方向检验。

## 实施路线

### 1.1 准备文件，可以在 CPU 机器进行

以下在同一 Bash 会话运行。假定工作目录位于持久盘，已有 MotionLab 检出目录，安装了 Git、uv 和 Python 3.12。两仓库并列。每次新开终端要恢复目录与环境变量。首次拉取若子模块失败，先修复网络和权限。

~~~bash
set -euo pipefail
umask 077
export ROOT="$PWD"
export CHECK="$ROOT/MotionLab/model-training/scripts/w0_check.py"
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
  --repo-type dataset --revision c3327a8013bf5213d0afe736f68b6393da10d84a --include 'MyoFullBody/gmr/KIT/*' --local-dir data/musclemimic
export REL=myofullbody/kit_n4096_euler_sgc100/model_016000.pt
uvx --from huggingface_hub hf download Beanpow/muscle-supermimic --revision d3fdd54eedea09411f5c9750ff59a61996febc9f "$REL" --local-dir weights
mkdir -p data/myofullbody
cp data/musclemimic/MyoFullBody/gmr/KIT/314/walking_medium08_poses.npz data/myofullbody/walk.npz
mkdir -p "$ROOT/runs"
export RUN
RUN="$(mktemp -d "$ROOT/runs/w0.XXXXXXXX")"
uv run --frozen python "$CHECK" assets | tee "$RUN/assets.json"
git submodule status > "$RUN/submodules.txt"
sha256sum uv.lock data/musclemimic/kit_kinesis_*.txt > "$RUN/inputs.sha256"
uv run --frozen pytest -q -rs --junitxml="$RUN/tests.xml" 2>&1 | tee "$RUN/tests.log"
uv run --frozen python "$CHECK" tests "$RUN/tests.xml" | tee "$RUN/tests.json"
~~~

**过关。** 确认 tests/test_env.py 中 MyoFullBody 的解析与模拟器一致性、训练保存及重载测试真正执行。缺少 MS-Human-700 的可选样例可跳过，记录跳过清单。仅看到 pytest 返回 0 不足以证明两种身体均通过。lists 读取上游两个清单，核对 972/108、无重复无交叉。assets 进一步检查上游代码、测试、子模块、两份拆分、权重 SHA-256、动作布局、帧率、四元数及全部 NPZ 的相对路径与文件指纹。tests 要求目标身体十项环境测试均运行并通过。指纹仅用于复现，不证明下载源可信。仅加载可信来源文件，因上游会反序列化完整检查点。记录 HF 下载修订号并在后续使用 hf download 的 --revision 固定。若 403，先检查同一账号是否获批。若权重不可用，另行计划从头训练跟踪器，不更换为来源不明的文件。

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
uv run --frozen python "$CHECK" eval "$RUN/eval.log" "$RUN/kit.npz" | tee "$RUN/eval.json"
~~~

**回放核查。** eval 校验测试名称及次序、活跃掩码、失败清单和汇总一致性。上游评测会重置已完成的环境。只统计 alive 为真的帧，不能把重置后记录的片段接到前一次动作。kit.npz 仅用于检查回放，不含完整兴奋指令和物理子步接触，不能拿来直接监督世界模型。

**时间轴验收。** [片段索引](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/tasks/tracking/mdp/motion.py)把最后一帧计入片长，[终止条件](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/tasks/tracking/mdp/terminations.py)在到达末帧的转移结束。脚本按步前记录检查 f、clip_start、clip_len 与 ref_qpos。成功片段的有效步数必须等于帧数减一，提前结束必须出现在失败清单。最后一步也可同时触发失败，故长度完整不能反推成功。重置后的无效行不计入该片段。日志与回放必须来自同一 RUN，不凭轨迹反算跟踪分数。

**参考值。** 模型卡在 108 条留出动作上报告 Warp 平均归一化回报 0.903，失败 0。W0 工程初筛设为回报偏差 ≤0.02、失败 ≤2、100 Hz、354 维激活且数值有限，记录差异再判断是否能作正式复现。0.903 是跟踪回报。原作者在较早提交上加载过该权重。若新提交偏差大，先在独立检出目录复核模型卡所列 913d0a5、求解器和设备，不用调松终止阈值。不要选用名称相近的无 sgc100 的 12000 步旧档，作者记录该次训练后来梯度爆炸。

### 1.3 验证训练链路

只在评估通过且剩余租期允许时执行。此处从随机初始化开始短跑，验证反传、保存和重新加载。不会微调上一步权重。默认 100 Hz，世界模型独训 500 轮，再更新策略 100 轮。减少并行度节约显存。可选 GNU timeout 限制进程，最长 45 分钟。新会话保证 RUN 唯一。

~~~bash
# Same GPU session and RUN as 1.2. Never reuse another run's logs.
uv run --frozen python "$CHECK" eval "$RUN/eval.log" "$RUN/kit.npz"
test ! -e "$RUN/logs"
export NAME="w0_$(date -u +%Y%m%dT%H%M%SZ)"
timeout 45m uv run --frozen train "$TASK" --log-root "$RUN/logs" \
  --env.commands.motion.motion-file data/musclemimic/kit_kinesis_train.txt \
  --env.scene.num-envs 1024 --agent.buffer-steps 500 --agent.pi-batch 2048 \
  --agent.seed 42 --agent.run-name "$NAME" --agent.max-iterations 600 \
  --agent.save-interval 300 --agent.log-interval 50 2>&1 | tee "$RUN/train.log"
mapfile -t FILES < <(find "$RUN/logs" -type f -path "*$NAME*/train_log.csv")
test "${#FILES[@]}" -eq 1
export OUT="$(dirname "${FILES[0]}")"
uv run --frozen python "$CHECK" smoke "$OUT/train_log.csv" | tee "$RUN/smoke.json"
test -s "$OUT/model_000600.pt"
sha256sum "$OUT/model_000600.pt" > "$RUN/checkpoint.sha256"
uv run --frozen ms-eval --task "$TASK" --device cuda:0 \
  --checkpoint "$OUT/model_000600.pt" --motion-file data/musclemimic/kit_kinesis_test.txt \
  --action-noise 0 --record "$RUN/reload.npz" 2>&1 | tee "$RUN/reload.log"
sha256sum --check "$RUN/checkpoint.sha256"
uv run --frozen python "$CHECK" reload "$RUN/reload.log" "$RUN/reload.npz" | tee "$RUN/reload.json"
~~~

**通过标准。** 600 轮完整结束、预热后有非零有限 Actor 梯度、无 nonfinite、物理与想象回报有限、最终档能重载部署策略。预热期每个日志点也检查 WM 损失有限，策略梯度只在预热结束后检查。reload 复核同一测试清单、时间轴、激活、失败清单和有限值。短跑新模型不要求达到预训练档分数。若超时，检查最后 iteration、设备和编译日志。若显存不足先降 pi-batch 至 1024、并行环境 512，再减 wm-batch 并记为新配置。若脚本找不到唯一目录，以 train.log 打印的真实路径核实，不能取其他实验的最后一档。检查持久盘已有 RUN、训练目录和权重指纹，关停计费资源。

## 关机与恢复

按 [MuJoCo 积分状态](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#state) 记录完整动力学输入和 warmstart，另存模型参数、策略历史、任务锁存、随机流、回放指针及归一化。不同后端分别恢复，不能假定二进制兼容。做一次中途停机恢复对照，缺缓冲则明确仅续训权重。独立检查点需可追溯来源，上游使用完整反序列化，参考 [PyTorch 加载说明](https://docs.pytorch.org/docs/stable/generated/torch.load.html)。权限、下载修订号、磁盘空间或重载任一未通过就先停计费。

下次先用相同 XML 和归一化重放同一初态，再决定续训。可视化随时可关，见[独立查看器](visualization.md)。

## 交付与停止条件

将 RUN、OUT、权重指纹、KIT 汇总、训练检查、重载结果和账单写入[进度记录](../PROGRESS.md)。只登记受控存储索引。1.2 或 1.3 失败先排版本与资源，暂停长租。

[总设计与路线图](../README.md) · 下一步 [W1a 力量举数据与冷启动](02-data.md)
