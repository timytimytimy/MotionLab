# 宽站距、髋肌路径与足底支撑

复现本页历史参考时，web_reference.py 加 `--legacy-hip-prior`。新实验见[髋旋转修正](squat-rotation.md)。

沿用[高屈膝人体](high-knee.md)和[胸腰段姿态定义](squat-mobility.md)。本轮 CPU 实验先试足跟中心间距 400 和 520 mm，保留 280 mm 对照。脚尖外转均为 30°。所有深度都是重心下降量。ATG 另看髋膝相对位置、腿部接触和完整稳定起身。

## 几何与受力

[同坐标肌肉对照表](squat-paths.csv)覆盖三站距、360 和 460 mm 两档参考最低点，共 432 行肌肉与关节轴组合。用 web_calibration.compare_paths 分别在两版人体上检查双侧路径、力臂、零激活和完全激活时的静态张力，对照相同腿部坐标的 OpenSim 供体。供体提供几何参照，不能据此认定真人张力。

宿主文件注释掉臀大肌上束和中束的绕行几何。只在临时副本中恢复两侧中束绕行，六姿势中该束相对供体的最大力臂差由 10.415 降至 0.341 mm。试开上束时，520 mm 站距的 460 mm 参考中，P3 到轴距离降至 37.29 mm，进入半径 40 mm 的圆柱，出现约 7.18 mm 路径跳变，已弃用。保留上束及阔筋膜张肌差异待查，最大分别约 22.3、42.8 mm。胫骨前肌和比目鱼肌差异约 3.38、0.61 mm。新版本在收录前检查两侧臀大肌路径长度变化与关节力臂积分，逐帧残差超过 0.01 mm 拒收。

原版静态扫描中，三档站距在右踝背屈 30° 时净被动力矩分别约 −17.7、−16.7、−15.9 Nm，髋屈 120° 时约 −31.2、−29.4、−27.4 Nm。这些随姿态变化的结果不足以推断应该扩大活动范围。保持原限位、摩擦、肌力和接触求解。

## 参考筛选与前向仿真

根据全身重心加速度计算所需地面合力，结合全身绕重心角动量变化求地面压力中心。用 17 个节点优化沿原动作路径的时间进度，再按 100 Hz 重算支撑多边形、关节范围、足跟位置、足向与深度。负余量表示压力中心越出支撑区域。优化只作用于离线参考，前向仿真只执行 438 路肌肉兴奋。搜索中的合力、倾覆力矩和压力中心误差依据局部接触预测计算，不直接施加到人体。

[30 组参考结果](squat-pressure.csv)中，原始余量均对应 2.06 秒原动作，时长列表示优化后的预算。360 mm 同时长优化后，三站距最差余量由 −29.69、−31.99、−34.44 mm 改善到 +6.18、+8.59、+8.46 mm。400 mm 只有 520 mm 宽站距在 2.40 秒通过，余量 +4.79 mm。460 mm 全部拒收。极端负值对接近零的垂直力很敏感。参考检查只给出必要条件，肌肉能否实现、脚是否打滑、起身是否稳定须独立验证。

## 复现

沿用高屈膝手册环境变量 D、PYTHONPATH、MOTIONLAB_KNEE_2023 和空目录 K。旧版实验取消 MOTIONLAB_GLUTE_WRAP。分开存储两版数据与权重。

```bash
export MOTIONLAB_GLUTE_WRAP=1
node scripts/web_squat.mjs "$K" --balance
for w in 400 520 280; do
  r="$K/$w"
  t="$K/t$w"
  python scripts/web_reference.py "$D" "$K/$w.json" "$r/native" --trunk --balance --aligned --gravity --smooth --upright --depths 320 340 360 400 460 480
  python scripts/web_inverse.py "$D" "$r/check" "$r"/native/*.npz
  python scripts/web_pressure.py "$r" "$t/native"
  python scripts/web_pressure.py "$r" "$K/slow$w/native" --steps 240
  python scripts/web_inverse.py "$D" "$t/check" "$t"/native/*.npz
  python scripts/web_plan.py "$t" "$t/$w-30-39-360-dyn.npz" --style 39 --stance "$w-30" --goal 360 --finish --cone --segment --pressure --settle
done
r="$K/280"
p="$r/280-30-39-320"
opts="--style 39 --stance 280-30 --goal 320 --finish --cone --segment"
python scripts/web_plan.py "$r" "$p-control.npz" $opts --settle
python scripts/web_plan.py "$r" "$p-rest.npz" $opts --refine "$p-control.npz" --stationary-feet
python scripts/web_learn.py "$p-rest.npz" "$p-rest" --verify-only
python scripts/web_widths.py "$p-rest/bc" --fit "$p-rest"
python scripts/web_widths.py "$p-rest/bc" --rollout 280-30
python scripts/web_widths.py "$p-rest/bc" --render
```

在两版人体各自的 K 目录生成路径对照原始表，按 clip、muscle、joint 匹配。坐标必须来自对应版本。

```bash
PYTHONPATH="scripts:$PYTHONPATH" python - "$K" <<'PY'
from pathlib import Path
import sys
from web_calibration import compare_paths
k = Path(sys.argv[1])
compare_paths([k/str(w)/"native"/f"{w}-30-39-{g}.npz"
               for w in (280,400,520) for g in (360,460)], k/"path.csv")
PY
```

## 实测结果

原节拍 320 mm 的首次末段搜索结束时只连续站稳 3 步。保留动作阶段兴奋，重新优化终段足部速度代价后，独立重放在第 251 步完成，连续稳定 50 步。以这 251 组状态与 438 路兴奋训练冻结 MuscleMimic 特征的 Shepard 插值 BC。重载后仅输入身体状态，闭环的姿态、肌肉激活、重心下降与腿部接触记录逐元素等于独立重放。相同初态可以精确复现训练轨迹，未证明泛化。未启动新 PPO。

|足跟间距 mm|同一 BC 的结果|360 mm 离线兴奋搜索 1 秒时下降 mm|2 秒时下降 mm|前 2 秒每 0.1 秒采样最大滑移 mm|
|---:|---|---:|---:|---:|
|280|2.51 秒完成，最深 321.54 mm|360.10|−1.86|21.60|
|400|1.24 秒跌倒|359.87|5.25|29.85|
|520|1.19 秒跌倒|365.42|61.55|42.60|

前两列与后三列是不同实验。用同一权重分别执行 `--rollout 400-30`、`--rollout 520-30` 检查站距迁移。成功动作最低点髋中心高于膝 106.7 mm，髋屈 113.3°、膝屈 104.3°、背屈 30°、外展 28.4°、外旋 7.6°。腰椎屈曲比开始增加 6.3°，T12–L1 增加 0.5°。双踝限位左、右受力时长 574.5、590 ms。未达到 ATG，也没有证明脊柱完全中立。

360 mm 三种站距均触发达深标记。280 和 520 mm 分别在 2.82、2.03 秒后肩胛接触几何不收敛，拒绝该转移。400 mm 实际最深 360.20 mm，1.96 秒时回到距起始高度仅 3.60 mm，但 2.46 秒跌倒。最低点双侧均值为髋屈 118.6°、膝屈 114.2°、背屈 29.6°、外展 34.4°、内旋 5.7°，腰椎屈曲增加 8.1°。宽站增加了外展，未保留外旋。没有腿部接触时，失败回放改为定格重心最低点。另做的 520 mm 站距、400 mm 目标使用 slow520 目录逆解和相同搜索选项，在第 127 步跌倒，滑移约 171 mm。不能把跌倒过程中的重心继续下降计入深度成绩。下一轮优先比较逐足切向速度与合力预测，保持接触求解和验收不变。
