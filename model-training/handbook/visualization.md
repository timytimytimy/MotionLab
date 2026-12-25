# 并行 · 训练可视化与失败诊断

[总设计与路线图](../README.md)

**目标**　复用现有查看器和日志工具，在物理回放中定位失败。

**路线**　W0 接 V0–V2 → W1 做 V3 记录 → W3 加自由杠 → 按需上 V4 抽样

训练进程可独立运行。首版采用最新已保存策略的独立评估，现场抽样等性能测量后再做。

## 工具分工

| 想回答的问题 | 可直接使用 | MotionLab 需要补的部分 |
| --- | --- | --- |
| 一批人现在能完成动作吗 | [mjlab play](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/scripts/play.py) 启动独立模拟，[ViserPlayViewer](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/viewer/viser/viewer.py) 提供浏览器交互、环境选择、检查点切换。原生窗口用于本地外力调试 | 多环境排布和可见性验收，显示档号、任务、载荷、辅助模式、失败原因。先用现有控件，缺项再加 Viser 面板 |
| 训练在进步吗 | [SuperMimic runner](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/rl/supermimic/runner.py) 输出训练 CSV 和 TensorBoard 事件。[ms-eval](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/tasks/tracking/scripts/evaluate.py) 独立评估 | 将开发集评估、R1–R8 及失败分布按迭代对齐。接入自主任务的评估入口 |
| 为什么这一次摔倒 | W0 可用 [ms-render](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/tasks/tracking/scripts/render.py) 看激活着色和参考叠影。借鉴 [Rerun 的 mjlab 扰动案例](https://rerun.io/examples/experiment-loop/mujoco_policy_eval) 同步回看姿态、动作和曲线 | 失败触发、终态保存、标准轨迹到 RRD 的转换与时间对齐。Rerun 不会自动理解本项目 NPZ |
| 哪些肌群、关节负荷发生变化 | 复用 MotionLab 的单体渲染与曲线 | 关节与肌束映射、单位、有效位和来源标记。先离线导入，不把 354 路激活当成 V92 张力 |

**版本边界。** [上游入口](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/pyproject.toml)通过 mjlab.tasks 注册任务。[锁文件](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/uv.lock)固定 mjlab 1.6.0、mjviser 0.0.14、viser 1.1.1、tensorboard 2.21.0。Viser 由 mjlab 启动，无需另建 WebSocket 服务。Rerun 独立环境读文件，不改 W0 锁。[ms-export-web](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/tasks/tracking/scripts/export_web.py)预计算参考片段的编码，不能作为无参考策略的发布链路。

## 画面来源与数据契约

1. **检查点评估**。首版默认。训练器将临时档原子替换为 model_*.pt。play 用独立环境加载一个可信档，手动选择同目录其他档。ms-eval --watch 在另一进程扫目录写评估表，不驱动浏览器换档。近实时自动切换若确有需要，由观察进程在回合边界检查新档、校验任务和形状、试跑有限值后整批重置，失败继续旧档。标出训练最新步、画面档号和延迟。固定对比时禁用自动切换。
2. **训练现场抽样**。后续可选。只读订阅同批训练实例，不能从查看器重置、推拉或暂停训练。初始抽 16 个固定 ID，另设轮换样本并显示抽样分母。每 10 个控制步抽一帧，按墙钟最多发送 10 批/秒，区分仿真时间与观看速度。只传刚体变换、杠、状态和摘要。选中单体后才取密集肌肉数据。设备端先选行，异步复制到有界缓冲，队列满覆盖旧预览并计数。禁用训练热路径逐环境 CPU 同步或等待网络。CUDA Graph 不兼容时把复制移到图外，先用 eager 验证，失败则关闭。
3. **历史回放**。从持久记录重建，不再次调用当前策略生成动作。回放暂停、拖动和倍速只改变本地时间轴。失败按发生时刻对齐，跨策略比较按发令、达深、锁定对齐，同时保留真实持续时间。训练、开发评估、封存盲测分目录，盲测结果在冻结前不得用于选档。

**画面布局。** 检查 [场景桥接](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/viewer/viser/scene.py) 的单环境过滤、环境原点和接触叠层。默认从 4×4 开始，试 8×8。只对显示副本做 x_display=x_world−origin_env+offset_tile，已去原点的轨迹只加网格偏移。骨骼、杠和力箭头同变换，力向量不平移。点击或选择按 run、rank、env、episode 联合定位，重置后不可悄悄切到新回合。若原生控件无法分开场景，再用 Viser 批量网格实例实现轻量骨架，单体保留高精度。相同轨迹的 16 个复制体只能测试渲染，不能证明策略多样性。

### 数据契约与故障隔离

- **索引**。每次记录有 schema_version、run_id、source、checkpoint SHA256 或采集时 policy_version、任务和人体版本、种子、rank、env_id、episode_id、辅助模式、载荷、控制与物理 dt、坐标约定、通道表和许可范围。训练迭代、累计物理步、回合控制步和墙钟独立保存。跨多个策略更新的轨迹逐段登记版本。
- **时间顺序**。保存步前 s[t]、兴奋 u[t]、子步接触、激活、步后 s[t+1]、本步奖励、终止或截断及原因。自动 reset 前截取终态。位置 m、角 rad、力 N、力矩 N·m、冲量 N·s，注明受力对象、参考点和四元数顺序。状态打在采样时刻，区间量打在区间末端。缺字段带掩码，回放断点禁止跨回合插值。
- **失败捕获**。独立评估优先全程记录。训练只对已选实例留最近 2 s 的 100 Hz 环形缓冲。丢杠、跌倒、无效接触、数值异常、超时分别触发。非终止异常再留最多 0.5 s，遇终止立即封口。每类保留首例和固定种子的抽样，配同条件成功样本。失败总数独立统计。记录队列有磁盘上限、丢失计数和完整性标记。评估缺帧须重采，预览可丢帧。断开前端、写满磁盘或导出失败不能中断主训练，检查点空间单独预留。
- **回放投影**。W0 的 names、alive、qpos、act、f、ref_qpos、fps 由 ms-eval 在步前采集或附带。使用 alive 选帧，参考取 ref_qpos[f[t,c]]。不将最后一个步前状态叫作跌倒终态。用同一版本人体模型及地址映射恢复完整 qpos，再前向运动学得到骨架。W3 另存杠自由关节。标准记录是原始依据，RRD、MP4 和 MotionLab 显示数据都可重建。缺少恢复所需的模拟器、随机数和策略记忆快照时仅承诺画面回放。
- **诊断视图**。Rerun 中 world/body、world/bar、world/contact 分层，曲线分组为 reward、activation、load、events。世界模型对照从同一状态输入同一串动作，分别记录物理与想象的 1/8/32 步预测和误差，遇终止截断。MotionLab 以稳定名称建立多对一肌群表，未覆盖项灰显。激活、主动张力、总肌腱力和逆解估计分别显示。诊断数据不得进入 Actor。

## 实施路线

按 V0–V4 执行，V 编号仅指本节工单。W0 先跑原定复现，设定的租期不变。V0–V2 用上游已有命令，V3–V4 涉及开发。下列命令已对照锁定源码，尚未在云机实跑。只有 W0 跟踪任务使用 motion-file，W1 自主任务另注册，禁用参考输入。

### V0 版本与远程访问

在 [W0](01-reproduce.md) 的 1.1–1.2 完成后运行。服务器每个终端恢复同一 ROOT、RUN、TASK、REL。OUT 在 1.3 训练启动后定位实际日志目录，不能预先指向旧实验。查看器、训练和日志服务分别启动。先在私网或隔离容器运行，云端防火墙拒绝外部直连可视化端口，检查实际监听地址。Viser 默认构造器未显式限定回环，SSH 转发本身不会关闭公网监听。共享主机优先用自定义入口传入仅监听 127.0.0.1 的 ViserServer。

~~~bash
cd "$ROOT/muscle-supermimic"
uv run --frozen python - <<'PY'
from importlib.metadata import version
for pkg, expected in {"mjlab":"1.6.0", "mjviser":"0.0.14", "viser":"1.1.1", "tensorboard":"2.21.0"}.items():
    actual = version(pkg)
    print(pkg, actual)
    assert actual == expected
PY
uv run --frozen play "$TASK" --help
uv run --frozen ms-eval --help
uv run --frozen ms-render --help
~~~

本地设置 SSH_TARGET 为已配置的云机 SSH 别名。按服务启动日志核对端口，若 8080 被占用则对应替换远端端口。连接后浏览器打开 http://127.0.0.1:8080 和 http://127.0.0.1:6006。若只能访问托管平台，用其带鉴权并支持 WebSocket 的私有转发。禁止公开共享 KIT 回放、权重、原始日志和未授权网格。

~~~bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8080 -L 127.0.0.1:6006:127.0.0.1:6006 "$SSH_TARGET"
~~~

### V1 看一批人 · W0 先单体再扩容

[查看器操作](https://mujocolab.github.io/mjlab/v1.6.0/source/viewers.html)。先用已下载的单片段与跟踪权重。只有单体成功才停止该进程并启动第二条。显存紧张时与训练错峰，勿在同一 GPU 盲开第二个大批量。下例第二条仅作渲染压测，使用训练清单。

~~~bash
uv run --frozen play "$TASK" --viewer viser --device cuda:0 --num-envs 1 \
  --checkpoint-file "weights/$REL" --motion-file data/myofullbody/walk.npz
~~~

~~~bash
uv run --frozen play "$TASK" --viewer viser --device cuda:0 --num-envs 16 \
  --checkpoint-file "weights/$REL" --motion-file data/musclemimic/kit_kinesis_train.txt
~~~

1. 确认页面显示 MyoFullBody，测试暂停、倍速、重置、跟随和奖励曲线。选中环境 0 与 15，关闭仅看选中环境的过滤。逐个检查姿态、原点、接触箭头与 ID。若叠在一起，先检查场景原点与显示偏移，不能改物理初态凑网格。原生查看器的 A 键只用于桌面版。浏览器扰动用显式环境事件。
2. 从 1、4、16 到 64 逐档压测。先关闭高精度肌肉与调试叠层，复测开启后的代价。各档预热 30 s，观察 120 s，记服务器仿真步速、显存、带宽、浏览器帧率、状态更新时间及交互延迟。首版目标为 16 人互不遮叠、连续更新中位数≥10 批/秒、局域端操作到画面变化 P95≤500 ms。64 为探索档，未达标依次关叠层、降面数、减实例，记录可用上限。不能把重复渲染同一状态计为新帧。
3. 用 1.3 的 OUT 目录内可信 model_*.pt 替换 checkpoint-file，测试在同目录两档间切换。比较时用同一初态和同一片段重置。W0 早期档可能摔倒，只验证加载、动作输出和终止，不要求学习成功。W1 必测删除参考数据后仍能自行启动。W3 再验自由杠、丢杠及辅助标记。

### V2 看曲线与回放 · W0

**训练曲线。** [TensorBoard](https://www.tensorflow.org/tensorboard/get_started) 读取本次 OUT。1.3 的训练命令会阻塞当前终端。边训边看时在另一终端用同一 NAME 运行 1.3 的 FILES 唯一匹配和 OUT 提取，等日志出现再启动。上游默认 logger 为 tensorboard，事件缺失时先查启动告警和 CSV，不重跑训练补曲线。

~~~bash
test -s "$OUT/train_log.csv"
head -n 2 "$OUT/train_log.csv"
uv run --frozen tensorboard --logdir "$OUT" --host 127.0.0.1 --port 6006
~~~

- 抽取三次已刷盘的 iteration，检查 train/wm_loss、train/wm_err8、train/imag_rew、train/sim_rew、train/pi_gradnorm、train/it_per_s、train/gpu_mem_gb 与 CSV。关闭平滑，用原始事件比对，允许 CSV 六位有效数字的舍入。预热期无策略更新不填假零。若断点恢复出现重复步数，按恢复段分目录，保留原始事件。
- W1 新增独立写入器输出 eval/success_rate、eval/drop_rate、reward/R1…R8 及有效样本数，按 checkpoint iteration 对齐，附实际环境步数。训练回报、想象回报、开发集成功率分图。用奖励上升但成功率下降的样例检查告警。指标缺失应显示未采集。每项成功率能从含失败的 episode 表复算。

**后台评估。** 下面只用训练片段检查轮询链路，正式选档换成事先冻结的开发清单并改 CSV 名。不得用 KIT 测试清单反复筛档。每个目录与 CSV 仅一个评估写进程。CPU 不支持当前后端或抢占严重时，改用独立 GPU 或训练后去掉 --watch 单次扫描。

~~~bash
uv run --frozen ms-eval --task "$TASK" --run-dir "$OUT" --device cpu \
  --motion-file data/myofullbody/walk.npz --action-noise 0 \
  --csv preview_walk.csv --watch
~~~

上游每轮扫描后等待 60 s，读取所有未评估的 model_*.pt，按迭代号跳过已有行。用 300/600 两档验证无漏档、重启不重复。不能在同一 CSV 混合不同清单或同编号的新 run。此模式只汇总，不会自动保存 NPZ。要保存回放，按 1.2 的 --checkpoint 与 --record 单独运行并给文件名加档号。评估读取部署策略 pi，若启用 EMA，不能用 pi_live 的即时动作核对。

**零开发的回放基线。** 复用 1.2 已授权本地记录，只导出一个片段前 5 s。需可用的离屏渲染后端与 ffmpeg。无 EGL 时先排查驱动或转移至有图形环境的授权机器，勿因导出失败判训练失败。

~~~bash
CLIP="$(uv run --frozen python -c 'import numpy as np,sys; print(np.load(sys.argv[1],allow_pickle=False)["names"][0])' "$RUN/kit.npz")"
MUJOCO_GL=egl uv run --frozen ms-render "$RUN/kit.npz" "$RUN/preview" \
  --clips "$CLIP" --seconds 5 --width 960 --height 540 --ghost
~~~

对照 alive 有效长度、导出帧率和参考叠影。100 Hz 控制回放导出 50 fps 时每两步取一帧，按时间对齐。颜色来自 act，不能用作肌力真值。无参考 W1 与新增杠铃拓扑不直接沿用此脚本。

### V3 失败诊断 · W1 开发，W3 补杠铃

1. **先离线**。计划在 model-training/scripts/ 下实现 export_rerun.py，在 src/ 下实现回放读取与关键点转换，tests/ 放无受限数据的合成夹具。转换拆两段。训练环境将 NPZ 和同版本人体转换为按帧的骨骼、杠和数值数组，独立工具环境只读数组并生成 RRD。首测 [rerun-sdk 0.27.1](https://pypi.org/project/rerun-sdk/0.27.1/)，单独锁依赖和同版查看器版本，安装不改上游锁。下例只验证文件写入与查看器，放在本地有桌面的授权工作区运行。

~~~bash
uv run --no-project --python 3.12 --with rerun-sdk==0.27.1 python - <<'PY'
import rerun as rr
rr.init("motionlab_smoke", spawn=False)
rr.save("motionlab_smoke.rrd")
for i in range(101):
    rr.set_time("step", sequence=i)
    rr.set_time("sim_time", duration=i / 100.0)
    rr.log("world/bar", rr.Points3D([[0.0, 0.0, 1.0 + i / 100.0]]))
    rr.log("metrics/bar_z_m", rr.Scalars(1.0 + i / 100.0))
PY
uvx --from rerun-sdk==0.27.1 rerun motionlab_smoke.rrd
~~~

2. **对齐**。按 [Rerun 时间轴 API](https://ref.rerun.io/docs/python/0.27.1/common/timeline_functions/) 验证第 50 步同时为 0.5 s 和 1.5 m。每次录制使用唯一 run/episode 标识。用 LineStrips3D 画骨架和杠，Arrows3D 画带比例尺的力，Scalars 画分项及激活。对照 NPZ 首、中、末有效帧，导出前后关键点误差建议≤1 mm，时间误差≤一个控制步。检查左右、上下、重置、缺测和乱序。把同帧送入 MotionLab 对照骨长与关键点，映射失败保留骨架回放。
3. **再采集**。独立评估先注入模拟丢杠、非终止滑移、超时及同批单实例重置。按设计保存触发前后缓冲、终态及原因。断言首帧异常无负索引、末帧失败不接下一回合，其他实例无变化。测试队列满、磁盘配额耗尽、进程退出后残缺文件不可当完整样本。输出事件清单、对应 RRD 和成功对照，按 episode_id 回查原始记录。
4. **扩展**。同一实际动作序列在物理与 WM 各回放一次，画并列骨架和误差，故意将预测错开一步确认测试报错。W3 增加杠铃位姿、掌背分担与接触冲量。W4 盲测冻结后才打开干预标签。W5 固定体型、载荷和初态比较不同偏好，不用不同样本的动画作因果对照。

### V4 训练现场抽样 · 按需实施

计划拆分只读采样器、独立 Viser 进程和健康统计。先用录制文件模拟生产者，再接训练循环。逐项比较纯训练、只记日志、并行评估、增加现场抽样四档。相同硬件、批量和种子，预热后各测三段相同更新数。报告物理步/秒中位数、显存增量、延迟 P95、丢帧与失败记录缺失数。采样额外吞吐损失建议≤5%，与同配置关闭采样比。并行评估开销另报。

用相同策略与固定输入检查开关采样不改变动作、奖励、重置和随机流。暂停页面、切断网络、重连和杀死观察进程时训练步数仍推进，检查点可重载。若影响训练先降采样，再关闭现场模式，保留独立 play、日志和离线回放。验收交付版本清单、启动参数、基准表、首个失败样本索引及处理结论，仓库只提交脱敏配置与汇总。

## 交付与停止条件

交付版本表、启动记录、吞吐基准和回放校验。任何观察进程影响训练，退回独立评估和离线记录。

[总设计与路线图](../README.md)
