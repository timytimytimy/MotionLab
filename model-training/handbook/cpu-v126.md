# CPU 126 · 原始深蹲、骨盆朝向与腰椎限位

[总验收](pre-rl-review.md) · [逐模块回归](cpu-v126/regression.csv) · [检查结果](cpu-v126/review.json)

## 样本与复验范围

[冻结记录 18399031](https://zenodo.org/records/18399031)，Capital University of Physical Education and Sports，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本轮处理为标记映射、逆运动学、逐帧重建和汇总。大文件下载事件超时后，文件实际已写完。[两包 MD5、SHA-256、目录和 CRC](cpu-v126/archive.json)均已复核。99 个 TRC、19 个 Squat.trc，零个 C3D。读取器按固定版本验证清单，不将任意 TRC 当作合格。只解读目录 1 的深蹲动作，其余人员未用于拟合和选型。封存人员身份仍须单独复核。

[读取器](../scripts/d0_trc.py)保留 14446 帧、39 点、原始时间戳。表头 DataRate 与 CameraRate 均为 120 Hz，OrigDataRate 为 200，采样时刻与 120 Hz 一致。单位为米，原始坐标转为 (X,−Z,Y)，按足尖朝向确定前向，再以双侧和身高顺序排错。空点、零点、重名、帧缺失和时间戳错误拒绝，不插值。双侧 ASI、PSI、KNE、ANK、HEE、TOE、SHO 进入开发链路。没有髋褶、膝顶、杠重、肌电或测力真值。

按骨盆高度局部低点分段，沿用 GroundLink 的 0.12 m 显著性与 1.2 s 间隔，选出前五个重复的 95% 高度往返区间。先跑第一条再跑五条并复核首条一致。五条共 982 帧，单一人员。逐帧保留标记和重建关节状态到私有目录。所有轨迹均不得作为训练集。

## 映射对照

![同一组动作的四条重建路径](cpu-v126/replay.svg)

- [初始回放](cpu-v126/trc.csv)把外侧皮肤点作为关节代理。模型足部关节锚点最大水平位移 20.05–23.77 mm，原始跟趾标记 2.54–5.43 mm。两种点不在相同位置，不能直接相减。图中另从每次第一帧将跟趾标记配准到足跟与脚趾骨段，后续按刚体运动重投影，报告相对原始标记的误差。
- [中心估计](cpu-v126/centers.csv)从已校验的 Rajagopal 模型提取骨盆四点与髋中心，逐帧做无反射刚体配准。膝踝外侧点按供体标记到中心的距离内移，小腿轴和足朝向给出横轴代理。足俯仰改为相对前 50 帧的变化。三项一起改变，不能由此分配每项贡献。[重投影](cpu-v126/replay.csv)最大水平误差从 36.45–42.56 mm 降至 13.31–16.32 mm。双侧距下关节靠近限位的侧帧合计 771 降为 4，左髋上限帧却从 200 增至 308。
- [加骨盆观测](cpu-v126/pelvis.csv)保留相同关节目标与初值，在残差中加入去平移的四点骨盆位置，避免只保留双髋连线时丢失绕该线的转动信息。前 50 帧定义静态模板。左髋接近上限的帧降至 0，峰值 103.61–107.65°。骨盆点平均误差从 43.49–52.64 降至 14.02–15.84 mm。该项进入拟合，不能独立证明髋角真实。标记输入相同，未改可动范围、肌力或接触参数。
- [足部测量](cpu-v126/feet.csv)仅用于离线重定向。每只脚跟跟随实测三维位移，足长轴跟随跟趾方向，绕足长轴的转动自由。使用站立前 50 帧求局部基准，在起始、底部、结束帧对照解析雅可比与数值差分，未将测量约束写到仿真里。跟趾重投影峰值 1.47–2.84 mm，地面穿透峰值 0.69–2.21 mm。拟合目标有变化，剩余关节目标的平均误差回升到 12.08–12.76 mm。at_limit 是全模型任一坐标接近边界，包括未拟合的中立位手指，不等于髋膝触顶。
- [独立点对](cpu-v126/holdout.csv)使用未进入目标的 C7–T10 和 CLAV–STRN，在每次首帧对齐躯干方向，检查剩余 977 帧。最终方案 15 个拟合主轴没有贴边，但背部方向平均误差 5.08–5.49°，五次均高于初始回放。胸前方向未一致改善。手臂没有按原始动作拟合。这是同人开发检查，不能推断跨人或运动学质量通过。
- [100 Hz 回放](cpu-v126/resample.csv)按原时间戳插值，根旋转用球面插值，再从主坐标求从属轴。5 条共 818 个采样点，尾段不足一步不补齐。MuJoCo 先差分再积分的最大坐标偏差 2.23e−16 以内，未见坐标越界。这里只查区间速度表示能否往返，未做肌肉驱动的动力学复现。

## 腰椎范围修复

[初始](cpu-v126/coordinates.csv)、[中心估计](cpu-v126/centers_coordinates.csv)、[骨盆观测](cpu-v126/pelvis_coordinates.csv)逐帧对照 15 个腰椎坐标和 14 个膝从属轴。膝曲线使用已安装的源样条，属于内部一致性。中心估计下出现 [6 帧 L3_L4_AR 限位](cpu-v126/stops.csv)。该从属角在供体允许区间内，旧范围却提前截断。保留这个反例，不能因后来换姿态不再遇到而删除。

[范围换算](../scripts/lumbar_image.py)读取已核验的 ch9.osim 与活动耦合。主轴用源区间乘主轴变换系数，从属轴用同一源区间乘自己的耦合系数，负系数排序。保留所有限位开关、等式及源域监控。982 帧固定姿态下，用 MuJoCo 重算实际约束行，错误限位从 6 到 0，骨段位置和方向逐元素不变。[源模型扫描](../tests/test_lumbar_image.py)检查三个方向各两侧的范围与段位姿。[动态对照](cpu-v126/native_image.csv)为 438 路同命令、三步长、每组 100 ms，30 个控制边界的状态与支撑一致。动态样本在范围内部，尚未验证大角度负重反力。只开放 Session(..., squat=True, lumbar_image=True) 候选，旧 W0 和默认环境保持原样。

## 复现

在 model-training 目录运行。Z 指向原版 ZIP 所在目录，P 为受控私有输出目录，O 为新建的汇总目录。仅发布统计。

```bash
mkdir -p "$P" "$O" "$P/first" "$P/check"
A="$Z/02_marker_based_data.zip"
python scripts/d0_archive.py "$Z"
python scripts/d0_trc.py "$TSM_DIR" "$A" "$P/base" "$P/first" 1
python scripts/d0_trc.py "$TSM_DIR" "$A" "$P/base" "$O" 5
python scripts/trc_centers.py "$TSM_DIR" "$A" "$P/center" "$O"
python scripts/trc_replay.py "$TSM_DIR" "$P/base" "$P/center" "$O"
python scripts/trc_stops.py "$TSM_DIR" "$P/center" "$O"
python scripts/trc_pelvis.py "$TSM_DIR" "$A" "$P/center" "$P/pelvis" "$O"
for d in base center pelvis; do
  python scripts/trc_check.py "$TSM_DIR" "$P/$d" "$A" "$P/check" 5
  case "$d" in
    base) file=coordinates ;;
    center) file=centers_coordinates ;;
    pelvis) file=pelvis_coordinates ;;
  esac
  cp "$P/check/coordinates.csv" "$O/$file.csv"
done
python scripts/trc_feet.py "$TSM_DIR" "$A" "$P/pelvis" "$P/feet" "$O"
python scripts/trc_holdout.py "$TSM_DIR" "$A" "$O" "$P/base" "$P/center" "$P/pelvis" "$P/feet"
python scripts/trc_resample.py "$TSM_DIR" "$A" "$P/feet" "$P/100hz" "$O"
python scripts/trc_plot.py "$O" > "$O/replay.svg"
python scripts/image_rollout.py "$TSM_DIR" "$DN_PROBE" "$O"
```

**判定**　两份归档与五条开发回放链路已跑通。五条均保留为诊断样本。胸背方向、动态地面承重和肌力可行性尚缺通过证据。下一次须先校核皮肤标记相对骨段的运动和胸腰分段，再在不使用标记约束的物理环境里复测。不得用降权或抬高地面掩盖误差。
