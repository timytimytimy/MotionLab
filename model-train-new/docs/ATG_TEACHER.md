# MyoFullBody 徒手全蹲动作审阅

**第一批三条旧参考已排除。** 下文保留 v1 的复现方式。旧表的腰段角只有 L5 对骶骨的局部角。重新计算骶骨到 L1 的完整相对转动，A、B、C 分别变化 49.63°、49.22°、47.15°。之前报告的单轴变化不能代表整段，也不能用于新示范验收。

### 2026-12-29 · 跟踪人体

新示范和跟踪环境统一使用 `motionlab.body.high_flexion.tracking_body`。保持旧 `assemble` 可复现。新人体的 L5 物理角按 OpenSim ch9 的三个 TransformAxis 映射，上面四段的比例除以相应的 L5 份额。五节的范围同步变换，关节原点使用子节段偏移。前屈 10° 的源动作过去会转 18.75°，现在整段转 10°。没有增加额外约束。腹部仍沿用宿主的 L5 父链，换算矢状面相对角，侧弯和轴旋随 L5。这部分未用 ch9 独立校准。

在 `MOTIONLAB_SPINE_SOURCE` 指向原版 ch9.osim、`MOTIONLAB_FLEX_ARCHIVE` 指向膝关节测量包时执行 `python -m unittest tests.test_spine`。163 姿态 × 5 节段，与 OpenSim 比较最大误差为 6.78e−11 mm、6.68e−11°。这验证的是坐标还原。整段相对站姿的三维变化 ≤5° 仅用作示范质量筛选，不给仿真人体加限制。

这一步给人看动作。每组输出从本人的初始站姿到全蹲再到原站姿的运动学参考。未运行训练、肌肉驱动闭环或力学可行性验收。当前状态为**待确认动作**，不能将这些位置序列标记成成功控制样本。

## 复现和查看

在完整 MotionLab 检出中安装仓库的 Web 依赖。需要 Web 的 `src/`、`packages/`、`assets/body.json` 和 `vendor/clarabel/`。仅含训练脚本的云端压缩包不含这些资源。使用本项目的 Python 环境、MuJoCo 3.16.0 和 Node。保留私有的 `runs/web-source/web-{40,60}.npz` 站姿资源，以及高屈膝供体的 `knee.npz` 和同目录的 `digest.json`。在 `model-train-new` 下选择一个新输出目录。

```bash
python train.py reference runs/teacher-atg-v1 \
  --config configs/atg-reference.json \
  --donor runs/experiments/65/donor/knee.npz \
  --web runs/web-source
```

直接在支持 WebGL 2 的浏览器中打开输出目录下的 `review.html`。脚本、骨骼网格和动作已内嵌，可离线使用。彩色人形是从关节变换构造的外观，骨骼模式使用模型的原始网格。拖动旋转，滚轮缩放，空格暂停，左右键以 10 ms 为单位移动。点“蹲底”或单选某组后，可在不同视角下看同一时刻。

需要 MP4 时，在已安装 playwright-core、Chromium、FFmpeg 的环境中执行以下命令。可用 `CHROMIUM` 指定可执行路径。四个视角各播放一次，开始时略停以便观察站姿。

```bash
node motionlab/evaluation/viewer/movie.mjs runs/teacher-atg-v1
```

## 运动从哪里来

1. [人体层](../motionlab/body/high_flexion.py)和此前[高屈膝人体](results/study65.md)共享构建函数与指纹。以 MyoFullBody 的 354 路版本为基础，保留已有髌骨、肌腱路径和大腿小腿接触代理。默认基准人体的原关节范围不变。体型配置依次缩放股骨、胫骨和腰段。腰段比例不代表整个躯干比例。
2. [Web 接口](../motionlab/data/web_squat.mjs)将每个实际人体的骨长、髋距、踝距和脚尖角送给[现有深蹲几何函数](../../src/motions/squat/geometry.js)。Web 以踝距为输入，显示和配置均用跟距。腿部两连杆、膝外移、起身小腿回收和节拍由编辑器计算。外负重为零。使用 Web 的躯干倾角趋势作软目标。
3. [轨迹生成](../motionlab/data/atg_reference.py)读取 Web 的 401 帧，转换为前、左、上坐标。用双侧髋膝位移、重心、前伸手腕和足位做离线逆运动学。目标重心下降 482.5 mm，取自项目深度区间的中点。上下两程各取 24 个求解节点，分别用各自的 Web 目标。平滑后在 2 ms 网格上还原关节耦合并投影到原足位。臂部前伸是这次选择的平衡姿势。初始猜测和姿态偏好用于离线求解，不进入控制策略。
4. [审阅规则](../motionlab/tasks/atg_preview.py)与[原生复读](../motionlab/evaluation/atg_preview.py)独立于训练。逐帧核对关节范围、耦合、足底几何接触、重心、头部高度和回站。ATG 沿用项目的重心下降 480–485 mm、两髋低于膝、双侧软组织接触代理有压缩。各腿及脚面接触的几何状态不证明地面反力、肌肉力或动态平衡满足要求。
5. [编排层](../motionlab/experiments/atg_preview.py)回读输出文件，一致后才交给[三维回放](../motionlab/evaluation/pose_view.py)。此入口不读取策略或优化器，未改动模型、PPO、奖励、终止、训练数据和默认训练入口。运动和网格保存在本机，勿上传到公开仓库。

## 2026-12-29 的三组样例

每组 4.61 秒。0–1.84 秒下蹲，1.84–2.16 秒停在底部，2.16–4.00 秒起身，剩下 0.61 秒保持原站姿。每组 2,306 帧逐一核对。脚跟和前足四个部位全程都有地面接触，其他部位均未撑地。所有受限关节都在范围内，回到原站姿。完整读数见[复核表](results/atg-reference.csv)。

| 组别 | 股骨 / 胫骨 / 腰段比例 | 跟距 | 单脚外开 | 重心下降 | 髋低于膝，取较少侧 | 平均屈膝 | 腰段变化绝对值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 100% / 100% / 100% | 425 mm | 24° | 482.25 mm | 140.0 mm | 136.5° | 26.5° |
| B | 103.5% / 99% / 94% | 480 mm | 31° | 482.47 mm | 144.1 mm | 136.1° | 26.3° |
| C | 95.5% / 104% / 105.5% | 350 mm | 15° | 482.09 mm | 151.1 mm | 139.5° | 25.1° |

**审阅重点**　腰段屈伸相对起始位置变化约 25–26°，头部随胸廓前倾。三组平均屈髋约 119.5°、踝背屈约 29.6°，接近当前人体的 120° 和 30° 限位。C 组最接近 140° 的屈膝上限。暂不将这些动作当作中立脊柱示范。三组同时改变了体型与站姿，无法据此归因或评判泛化。

## 数据接口

`manifest.json` 记录人体、供体、起始资源、Web 版本、各组请求与文件指纹。`A.npz`、`B.npz`、`C.npz` 可通过 `np.load(..., allow_pickle=False)` 读取。每帧保留本体的 `qpos[89]`、`qvel[88]`，另有 `points_m[8,3]`、`velocity_mps[8,3]`、重心、腰段和双侧关节等指标。跟踪点按骨盆、头、右膝、左膝、右踝、左踝、右前足、左前足排列。位置和速度为世界系米和米每秒。Web 源标记另按 100 Hz 存储，依次为右左髋、右左膝、右左踝。

跟踪目标借鉴 [KINESIS 的腿背跟踪点](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/utils/tracking_constants.py#L43-L52)。本项目按自己的骨盆、关节、左右顺序和时间网格取值。用 `motionlab.data.atg_reference.next_targets` 读取 116 个决策末端的位置和速度。前 115 步各 40 ms，末步 10 ms，无跨动作拼接。文件未提供肌肉兴奋、激活、地面反力或恢复指令，不可直接当成控制标签或中段动态重置状态。
