# CPU 26 · 全身路径跳变复核

[上轮](cpu-v25.md) · [绕行段](cpu-v26/objects.csv) · [全身方向对照](cpu-v26/tendons.csv) · [原版](cpu-v26/original.csv) · [六路候选](cpu-v26/candidate.csv) · [逐段干预](cpu-v26/isolate.csv)

![最大十二项长度残差](cpu-v26/jumps.svg)

## 发现

在腰椎六路改用无指定侧的候选上，仍找到 30 路不连续反例。20 路切换前后路径点数相同。按不同姿态采样，本轮 IL_L2_l 的端点入体残差达 2.86 mm，超过上轮已发现的 0.49 mm。两次结果均是样本值，不是全域上界。

- 23 路分别取消单个绕行段的方向点后，同一对近邻姿态长度差降至 0.001 mm 以下。右肱二头肌长头跳变 64.69 mm，定位到近肩端的球面，单独更改肘端无效。右前三角 94.36 mm、大圆肌 33.96 mm，胸大肌、背阔肌及部分手指伸肌也受影响。移除方向只定位分支，不代表短侧一定解剖正确。
- 另外 7 路都出现端点径向间隙过零。腹直肌左右约 21 mm，另有三路腰髂肋肌及两路喙肱肌。以前旧坐标超域下的腹直肌反例无法证明当前模型有误。本次按修正坐标的联合角域独立找到新反例，需重新打开腹直肌绕行问题。

## 方法和边界

1. 固定校正坐标的 416 路 MuJoCo 模型。176 路共 262 个绕行段，其中 246 个带方向点。另 240 路为无绕行对照。独立主坐标取满足所查从属范围的最长连通区间。种子 26，1,024 姿态逐一与去除全部方向点的副本对照。32 路有端点径向入体，52 路长度差超过 1e−5 mm。圆柱按引擎无限轴向计算，另记轴向越界。方向敏感本身不判错。
2. 种子 2601，24 对全身姿态各插值 64 格。每路取长度增量与雅可比沿路径积分梯形近似偏差最大的格。超过 0.001 mm 时逐次选择偏差更大的半格，记录第 7、14、21 次细分的有符号残差。末轮大于 0.001 mm 的进入单段复查。该值仅用于找反例。记录的线号、格号、比例与种子可复查。连续但有曲率的路径也可能在粗格触发。
3. 单段复查取记录中心两侧 2⁻²⁶ 比例，先复核跳变量，再逐段仅取消一个方向点并恢复，按相同姿态计算。这里只保留每路一个窗口。有限扫描无法排除其余窗口，未筛自碰撞或数据可达性，不可推断实际任务发生率。该测试针对固定路径版本，不能替代移动路径及独立肩胛复测。
4. [Christophy 原文 §2.5、图 2.6–2.7](https://spine.berkeley.edu/papers/Miguel-Masters.pdf)已讨论固定半径圆柱与脊柱曲率变化造成的脱绕，并举例在椎骨上设置中间点。示例肌束与本轮不同。先对照骨段、实测附着与独立源力臂，再决定分段路径。肩部须检查原椭球与球面替代、动态路径及方向点的组合，不允许默认全身取消方向。

## 复现

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=model-training/scripts:$PYTHONPATH MECHANICS_DIR=donors
python model-training/scripts/wrap_screen.py donors "$W/routes"
python model-training/scripts/wrap_work.py donors "$W/routes"
python model-training/scripts/wrap_work.py donors "$W/routes" --all
python model-training/scripts/wrap_isolate.py donors "$W/routes"
python -m unittest discover -s model-training/tests -p test_wrap_work.py
```

这里 wrap_work 的 --all 仅指 CPU 25 的六个 quadrant=all 路径。未改变默认训练人体，回归测试确认故障可复现。
