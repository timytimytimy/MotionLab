# CPU 61 · 世界模型能否给出可用的动作梯度

![旧起点实测](cpu-v61/wm.svg)

[物理恢复实验](cpu-v60.md)表明纤维必须进入状态。单段连续记录 136 位姿、135 速度、436 激活、416 根原模型纤维和 20 个肩带槽位，合计 1143。肩带仅 4 路有独立弹性状态。记录 436 路兴奋与逐脚垂直冲量。数据限定在本地诊断，禁止跨 reset 拼窗或作为正式放行样本。

激活按 [MuJoCo 3.6.0](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_util_misc.c) 与 [OpenSim 4.6](https://github.com/opensim-org/opensim-core/blob/4.6/OpenSim/Actuators/MuscleFirstOrderActivationDynamicModel.cpp) 的分段动力学计算。三组步长与积分组合各取三个 8 步窗口，双精度激活最大绝对差 0。离开分段边界后导数与中心差分最大差 1.11e-10。该结果只验证激活层。

两层各 128 单元，100 次 Adam。两个随机动作序列各 32 个周期，50 个重叠窗口。第三组只更换动作种子，共用同一起点。[原输出](cpu-v61/pilot.csv)到[训练集均值中心化](cpu-v61/centered.csv)，32 步最大单脚累计冲量误差从 92.166 降至 0.192 N·s，仍差于常数均值 0.155。根位置误差 2.88 mm，119 个转轴平均误差 0.0242 rad，10 个滑轴 10.15 mm，后者差于匀速 3.22 mm。

[方向检查](cpu-v61/gradients.csv)只在首步施加单位肌群方向的正负扰动，固定后续指令。对根高度和双足累计冲量比较物理中心差分与网络反传。12 个非零值只有 6 个同号。臀大肌四项物理响应为零，见[根因](cpu-v62.md)。双脚持续承重不能证明接触点集合不变。禁止接入策略更新。

## 复现

在 model-training 下使用私有空目录 PRIVATE，先完成 CPU 60 环境准备。

```bash
set -e
export ML_FIBER_START=legacy
out=out61
mkdir -p "$out" "${PRIVATE:?}"
for pair in "1 euler" "0.5 split" "0.25 rk4"; do
  read -r ms method <<< "$pair"
  python scripts/wm_probe.py "$TSM_DIR" "$DN_PROBE" "$out" "$ms" "$method"
done
for seed in 201 202 203; do
  python scripts/wm_collect.py "$TSM_DIR" "$DN_PROBE" "$seed" "$PRIVATE/$seed.npz"
done
python scripts/wm_fit.py "$PRIVATE" "$out"
for group in quadriceps glutes calf shoulder; do
  python scripts/wm_direction.py "$PRIVATE" "$out" "$TSM_DIR" "$DN_PROBE" "$group"
done
python scripts/wm_direction.py "$PRIVATE" "$out"
python scripts/wm_plot.py "$out" >"$out/wm.svg"
PYTHONPATH=scripts:tests python -m unittest test_wm_cpu -v
```
