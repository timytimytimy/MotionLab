# 深蹲活动度与胸腰段控制

## 证据和适用范围

在 [438 路高屈膝 CPU 人体](high-knee.md)上做活动度复核。未修改摩擦、碰撞、肌力、限位、时间预算或连续站稳标准。动作达到原环境判定时另看胸腰段变化、双侧髋旋转、足底支撑和腿部接触。

- [真人记录](https://zenodo.org/records/18399031)只使用开发对象 1 的前五次重复。足跟至足尖的俯仰加上小腿在足向上的倾角，估计整足相对小腿的运动。骨盆前后标志确定骨盆局部前方，骨盆同侧表面中点至膝标志估计大腿方向。最低点小腿倾斜约 21–24°，大腿相对骨盆投影约 77–85°。均为皮肤标志代理，不能直接换算距小腿铰链或髋关节中心的极限。五次记录不足以标定这个人的最大活动度。
- 供体 RajagopalLaiUhlrich2023 的髋屈上界为 120°，踝角上界为 50°。坐标定义域不能当作负重生理范围。[分段足研究](https://www.mdpi.com/2076-3417/13/12/7285)和[个体化深蹲研究](https://pubmed.ncbi.nlm.nih.gov/31818133/)提供动作统计，不能单凭均值推断最大活动度。沿用宿主 30° 背屈、120° 髋屈的硬边界，保留个体标定任务。下一份标定数据需要深屈膝时同步的足段、骨盆和股骨姿态及载荷。
- [逐度静力检查](squat-capacity.csv)在 280 mm / 30°、目标下降 460 mm 的重定向底姿中，单独改变一侧一个角度，其余位置固定。只使用临时运动学数据，不写入任何训练状态。within_source 为 0 的行只是外推。对 416 路基础肌肉计算长度差分和力臂，另 22 路肩带不计入下肢。使用静态肌纤维平衡的零激活和全激活两个端点，按力臂符号相加，得到孤立轴估计。未计重力、接触及关节限位，不能代表多关节同时可用的力矩或人体生理极限。
- 右踝 30、35、40° 的背屈方向力矩上端分别为 26.32、15.19、4.74 Nm，右比目鱼肌静态零激活张力约 586、760、938 N。右髋 115、120、125° 的屈曲方向上端为 10.09、−2.30、−13.13 Nm。负数代表该姿势下上述端点组合仍偏伸髋，并不能证明人体无法在重力下继续下降，也不能证明屈髋范围应增加。左右两侧、104 个角度检查均通过长度差分验证。静力检查没有验证碰撞形状或包络面在源范围外有效。

## 复现与判读

沿用高屈膝手册开头的环境和 Web 文件生成步骤，模板列表加上 (280,30,39)。设定同一批次的最大深度，保持网格一致。

```bash
r="$K/calibration/280"
python scripts/web_reference.py "$D" "$K/280-30.json" "$r/native" --trunk --balance --aligned --gravity --smooth --upright --depths 280 320 360 380 400 420 440 460 480
python scripts/web_calibration.py "$D/18399031/02_marker_based_data.zip" "$r/native/280-30-39-460.npz" "$K/capacity.csv"
for g in 280 320 360 460; do
  id=280-30-39-$g
  python scripts/web_inverse.py "$D" "$r/check" "$r/native/$id.npz"
  python scripts/web_plan.py "$r" "$r/$id--cone--segment.npz" --style 39 --stance 280-30 --goal "$g" --finish --cone --segment
done
```

新参考的 gravity 项软惩罚 T12–L1 以上整体重心相对该关节前后力臂的变化及髋屈行程过早耗尽。segment 在离线兴奋优化中分别计入五段腰椎和独立 T12–L1 的预测运动误差。角度变化相对各自站姿，屈曲为正。二者均不能代替脊柱各节的临床中立位判定。控制执行仅发送 438 路兴奋。

## 对照和训练

[轨迹记录](squat-mobility-search.csv)采用下降段最接近目标高度的帧。peak_mean_knee 包括失衡，不能作为成功深度。结果包含 4 次通过、4 次超时和 8 次跌倒。另有 400 mm / 30°、目标 320 mm 在子步 3931 接触求解未收敛，未保存为有效轨迹。各组有复用前缀，不能据此计算独立随机试验成功率。

- segment 与 cone 是上轮前伸手臂的 360 mm 参考，分别增加胸腰段预测误差、胸腰段加摩擦余量。其余采用 gravity 与 aligned。com 另加 --centroid。velocity 使用 --stationary-feet --segment。short 缩短下蹲和起身为 84、98 个时间间隔，其他组为 92、114。全程仅改离线求解。
- 原 280、320 mm 的 --cone --segment 解在恢复期末分别连续稳定 43、38 步，按原标准拒绝。新 --refine 只读超时样本的兴奋指令，从初始站姿前向重放前 206 步，重新求解最后站立阶段。末端参考速度使用静止边界。landmarks 在优化里计足部位置与速度残差，rest 计足部速度残差并保留摩擦及胸腰段代价。两者都没有修改碰撞、摩擦、接触力或关节约束。对原轨迹和新轨迹按同一 300 步预算、连续稳定 50 步验收。独立重放通过后才允许 BC。
- 360 mm 首次出现显著后移，0.90 秒时身体重心相对右踝中心后移约 50 mm。460 mm 同时刻后移约 155 mm，髋屈达到限位，最终跌倒。增加 --centered 将前后重心偏移与高度等权计入离线求解，检查相对初态水平前后漂移不超过 1 mm，仅用于几何对照。相同拟合网格的 460 mm 参考腰椎累计变化接近 48°，不作为中立脊柱示范。动态过程中重心允许移动。

```bash
for g in 280 320; do
  id=280-30-39-$g
  p="$r/$id-landmarks"
  python scripts/web_plan.py "$r" "$p.npz" --style 39 --stance 280-30 --goal "$g" --finish --refine "$r/$id--cone--segment.npz" --support
  python scripts/web_learn.py "$p.npz" "$p" --verify-only
  python scripts/web_widths.py "$p/bc" --fit "$p"
  python scripts/web_widths.py "$p/bc" --rollout 280-30
  python scripts/web_widths.py "$p/bc" --render
done
# rest 对照把 --support 替换为 --stationary-feet --cone --segment，另设目录。
out="$K/calibration/shared"
python scripts/web_widths.py "$out" --fit-depth "$r/280-30-39-280-landmarks" "$r/280-30-39-320-landmarks"
python scripts/web_widths.py "$out" --rollout 280-30@280
python scripts/web_widths.py "$out" --rollout 280-30@320
python scripts/web_widths.py "$out" --render
```

## 结果边界

[离线联合对照](squat-coupled.csv)运行 `python scripts/web_mobility.py "$D" "$K/280-30.json" "$K/coupled.csv" --coupled`，固定 gravity、aligned、centered，按 460 mm 最大深度另拟合网格。相对于 source 的踝 35、40° 和髋 130° 只改变离线求解域，每组断言真实引擎范围不变。没有输出可进入训练的姿态。460 mm 截面同时用 40° 和 130° 才在本次六种局部解里将腰椎变化降至约 3°，但同时髋内旋约 12.7°，髋屈约 128.7°。部分截面的足位和深度误差超出准入要求，不应视作有效动作。这些结果不构成不可达性证明或调整硬限位的依据。

[重载闭环](squat-mobility-control.csv)使用冻结 MuscleMimic 特征的 Shepard 插值 BC。landmarks 两个训练目标合计 501 对样本，训练一份共享模型。分别给定 280、320 mm 固定目标，从同一初态重新执行。另对两种末段优化的两个目标逐个独立训练。六次重载的姿态、激活、深度及腿部接触均与对应的独立重放逐帧相同。控制推理无逐帧动作参考。未验证新站距、未见深度、抗扰或 PPO。

|目标 mm|实际下降 mm|腰椎五段屈曲变化|T12–L1 变化|髋外展|髋外旋|屈膝|支撑通过窗口|
|---|---:|---:|---:|---:|---:|---:|---:|
|280|280.77|2.41°|0.43°|28.16°|11.15°|97.65°|248/250|
|320|321.55|6.15°|0.53°|28.39°|7.46°|104.39°|233/251|

两次最低点均通过支撑条件，仍有部分窗口未满足双脚与后足受力和滑移联合条件。双侧踝接近上限。两者均未达到 ATG。停止继续扫描末段平衡参数，下一步应在深屈膝参考生成时联合求解全身质心加速度、角动量和足底可行压力中心，筛除失衡和代偿轨迹，并与真实深屈膝测量比对。
