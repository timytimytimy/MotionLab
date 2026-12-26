# CPU 151 · 80 mm 起身时为什么出现两种失败

[进度](../PROGRESS.md) · [本机原始对照](ppo-paired.md) · [原始摘要](shallow-results.json) · [拒绝规则](cpu-v150.md)

**判断**　保持现有肩胛接触保护。920 ms 后的一个窗口，控制器对速度的反馈决定了两组试验是否拒绝。控制器需要兼顾左右肩带与躯干。缩短积分步长没有让同一组肌肉指令通过。没有找到支持扩大关节范围、强迫肩胛贴合或调高肌力的证据。

## 四条轨迹

重建 middle11 的搜索初值。用 CPU 149 的私有记录和原四维搜索结果展开动作基，复算原六组 390 ms 探针，沿用原舍入、种子 92 与第二组回归提案。设定 80 mm、200 窗，无参考轨迹。没有载入本机 PPO 权重。在线策略在达深前后给出两组不同的 10 维请求，包含 8 个协同方向和 2 个反馈系数。控制器根据 84 个坐标的位置和速度求有界分配，再发出 438 路兴奋。每 10 ms 更新一次。

| 物理步长 | 指令来源 | 下降峰值 mm | 完整窗口 | 最长连续稳定 | 第一处失败 |
|---|---|---:|---:|---:|---|
| 0.5 ms | [在线反馈](cpu-v151/closed-0.5.json) | 88.84 | 92 | 0 ms | 925 ms 后的右肩胛候选相交 |
| 0.25 ms | [在线反馈](cpu-v151/closed-0.25.json) | 88.95 | 161 | 50 ms | 1614.75 ms 胸腰 T12_L1_FE 越界 |
| 0.25 ms | [固定 0.5 ms 的兴奋序列](cpu-v151/fixed-0.5-at-0.25.json) | 88.76 | 92 | 0 ms | 926 ms 后的右肩胛候选相交 |
| 0.5 ms | [固定 0.25 ms 的兴奋序列](cpu-v151/fixed-0.25-at-0.5.json) | 89.03 | 125 | 0 ms | 1253 ms 右拇指腕掌关节 cmc_flexion_r 越界 |

四条都在 370 ms 首次达深，均未完成连续 500 ms 恢复。开放回放会累积偏差，固定指令下的右手越界不等于握持能力不足。在线细步长终止角 −28.663°，下限 −28.648°。最后一个完整窗口为 1610 ms。关节越界时间与预测拒绝前的实际积分时刻分开，失败窗口不参与曲线或训练。

原本机摘要与本次重建的首次失败类型、窗口编号和几何重解次数（17 / 0）一致。细步长历史最长稳定 6 窗，此处为 5 窗，微量接触功也不同。无本机原逐帧数据，不能证明逐位一致。保留两份记录。

## 区分步长、肌肉指令和历史状态

1. [两条在线轨迹](cpu-v151/comparisons.json)的前 93 个上层请求完全相同。首窗肌肉兴奋逐路一致，10 ms 末 416 路激活差 RMS 已达 0.00004167。第二窗兴奋差 RMS 为 0.00008802。0.5 ms 首次出现几何重解在第 820 ms 窗，晚于最早的差异。未单独归因于某个积分器或肌肉公式。
2. 取 [9 个粗步长](cpu-v151/fork-0.5.json)和 [14 个细步长](cpu-v151/fork-0.25.json)窗口起点，每处保持同一完整物理状态与肌肉指令，分别积分一个 10 ms 窗。原速核对全部有效端点观测或拒绝时刻。改步长只在离线副本按同一物理时刻转换整数步号，核对原模型标识、积分状态、肌纤维、肩带、激活和上步速度解。正常重置规则不变。21 对完整，末两对分别同为肩胛拒绝和胸腰越界。
3. [920 ms 交叉试验](cpu-v151/swap.json)固定两个起点，交叉两个步长和两份下一窗兴奋，共八次。采用原粗步长兴奋的四次全部拒绝，采用细步长兴奋的四次都能走完这一窗。原粗步长[网格独立检查](cpu-v151/witness.json)在右间隙 0.01214 mm 时发现下一候选有 4 对相交三角形，候选没有执行。
4. [反馈拆分](cpu-v151/feedback.json)先用原位置和速度重建分配，逐元素比对真实控制。仅换计算分配时使用的速度，两边都反转结果。仅换位置均不反转。实际身体状态未改写。最大兴奋差为右前锯肌上束通道的 0.08138。只替换粗轨迹的右肩带 19 路后，右侧避开而左侧候选相交。不能据此单调一块肌肉或将该窗口外推为全程解。

## 动作和受力

[粗步长](cpu-v151/loads-closed-0.5.json)与[细步长](cpu-v151/loads-closed-0.25.json)的右股外侧肌都在 450 ms 窗达到最大平均张力，分别 2156.56 和 2156.59 N。窗末激活 47.51% / 47.52%。右膝屈曲为正，肌肉合力矩 −98.77 / −98.76 N·m，其中股外侧肌贡献 −73.80 / −73.79 N·m。双足竖向冲量与重心动量变化的最大绝对残差分别为 0.00259 / 0.00135 N·s。

每个子步把 416 路张力和力臂投影到右髋屈曲、膝屈曲和踝轴，合计与求解器同轴施加矩核对，容差 1e−7 N·m。表中力和矩为完整窗均值，误差保留到小数点后 12 位。仅作仿真内部一致性检查。未计算关节反力或真人肌电。视频用有效姿态与原模型可视肌腱路径着色，路径只作示意，停在最后有效帧。

## 复跑

在 model-training 下执行。公开复核只要 Python 标准库，核对曲线和试验关系。私有复算还需 [CPU 149 数据](cpu-v149.md#复跑)、人体资源与相同求解库。图像依赖 C 编译器、Pillow、FFmpeg 和中文字体。不要提交快照、指令、人体或权重。

```bash
python scripts/bridge_review.py handbook/cpu-v151
set -e
: "${O:?private output directory}"
R="$O/bridge151"
python scripts/bridge_seed.py "$O/transfer149/data" "$R"
for h in 0.5 0.25; do
  python scripts/bridge_pair.py "$R" --ms "$h"
  python scripts/bridge_fork.py "$R" --ms "$h"
done
python scripts/bridge_pair.py "$R" --ms 0.5 --donor 0.25
python scripts/bridge_pair.py "$R" --ms 0.25 --donor 0.5
python scripts/bridge_fork.py "$R" --swap
python scripts/bridge_feedback.py "$R"
python scripts/bridge_review.py "$R" "$O/public151"
python scripts/bridge_review.py "$O/public151"
export SQUAT_FONT="${SQUAT_FONT:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}"
python scripts/bridge_movie.py "$R" "$O/MotionLab-Bridge-151.mp4"
python -m unittest test_bridge_pair test_dip_transfer test_dip_intent test_dip_policy test_dip_balance test_rib_backward test_rib_replay test_squat_judge test_squat_transition test_rib_native test_support_clock
```

本次 61 项定向测试通过。只要没有新的同状态同输入反例，结束这次接触排查。下一轮交付为配对的恢复控制实验，先保留 40 mm 无扰动基线，加入能反映前后失衡和躯干运动的反馈，对照 80 mm 完整往返和双向抗扰。保持物理参数、失败定义和每项门槛。暂不启动正式训练。
