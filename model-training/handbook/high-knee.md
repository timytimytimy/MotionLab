# 438 路高屈膝开发人体

## 范围

原人体仍是默认值。仅在单独的 CPU 实验进程内设置 `MOTIONLAB_KNEE_2023`，指向[指定版本的 OpenSim 供体](https://github.com/opensim-org/opensim-models/blob/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/RajagopalLaiUhlrich2023.osim)。按文件摘要检查来源。新图表、腿部传动和接触组成一套模型。维持 136 个位置分量、135 个速度分量、438 路兴奋、0.5 ms 积分和 100 Hz 决策。未改肌力、摩擦、踝髋上限或原人体的膝限位。新供体自身的主坐标范围为 0–140°。旧 GPU 后端尚未移植这组变换。

- 用新版胫骨相对股骨的刚体变换重建宿主两条平移轴和次级转动。投影平面由供体全范围位移的前两个主方向决定。双侧每度对照，最大胫骨位置差 0.267 mm 以内，旋转差 0.00025° 以内。重置时重新求足跟位置、足向与水平重心，原始站姿的从属角度不能直接复用。
- 髌骨在 0–120° 使用源模型采样。在 120–140°，按末 20° 轨迹拟合圆弧，旋转按末端切线平滑过渡，采用每度膝屈约 0.66° 的相对增量假设。[动态深屈膝透视研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC3728417/)报道的是总体关系。新段属于估计，尚无该人体的个体轨迹验证。140° 与原文件样条外推的差异约 2.0 mm、6.8°，两者都不能当作实测。
- 保留原生肌纤维动力学和中立位长度。双侧股中间肌、股内侧肌、股外侧肌、股二头肌短头使用供体肌腱单元长度相对中立位的变化量。长度曲线的同一导数进入肌腱速度和肌肉传动。保留宿主跨关节路径，不直接移植另一人体的力量参数。骨骼回放中的肌肉线为显示代理。逐度扫描固定髋屈 119°、踝背屈 30°，检查十条跨膝路径，不能替代多姿态力矩标定。
- 大腿与小腿各选取附着于骨段的材料点，按欧氏距离的压缩量施加等大反向共线力。采用 Hertz 型单侧势能，几何、逆动力学、兴奋搜索与原生前向重放使用相同接触定义。参考[滑铁卢大学测力研究表 4-1](https://dspacemainprd01.lib.uwaterloo.ca/server/api/core/bitstreams/f72b7a91-1ef0-4bac-be6f-80e92f4784ab/content)男性组的起始角 135.5°、力峰值处角度 146.1°、约 1 N/kg 和 13.9 cm 压力中心。用等长两段的弦长变化标定压缩尺度，没有让关节转到 146.1°。真实受力由当前几何计算，接触点、刚度和无滞回假设都是代理。140° 单侧约 21.89 N，储能约 0.086 J，接触力矩约 −2.77 Nm，静态虚功与势能导数之差小于 0.000028 Nm。
- 原来重心高度低于 450 mm 直接终止，可能误杀深屈膝。新模式保留头部高度、水平漂移、碰撞、接触求解及关节检查。重心低于 450 mm 时，要求双髋均低于同侧膝、头高于躯干、躯干高于地面且双脚各自承重。达深仍需双脚和后足支撑及滑移检查，最后连续稳定 50 个决策步。没有修改动作成功的判定，也没有把低重心本身作为 ATG 成功。

## 复现

在 model-training 下使用[上一轮的私有资源](atg.md)。每个模型使用独立的输出目录。传入命令的目标数字均表示重心相对站姿下降量，单位 mm。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
export MOTIONLAB_KNEE_2023="$D/whole/webid/atg/2023.osim"
K=$(mktemp -d "$D/high.XXXXXX")
python scripts/high_knee.py "$K/audit.csv"
node scripts/web_squat.mjs "$K/web.json" --deep
python - "$K" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/'web.json').read_text())
for w,t,s in [(520,15,37),(520,30,39),(400,15,37),(400,30,39)]:
    c=next(c for c in a['clips'] if (c['mm'],c['toe'],c['style'])==(w,t,s))
    c.update(down=92,up=114,hold=0)
    (p/f'{w}-{t}.json').write_text(json.dumps(dict(a,clips=[c])))
PY
```

生成深蹲参考、反解种子、搜索、独立验证、训练并重载。先设置与 [Web 深蹲](web-deep.md) 相同的私有资源和 Python 路径。切换模型后从参考重新生成，禁止混用不同人体的反解缓存。

```bash
r="$K/d520"
python scripts/web_reference.py "$D" "$K/520-15.json" "$r/native" --trunk --balance --upright --smooth --depths 420 460 480 490 500 510
key=520-15-37-460
python scripts/web_inverse.py "$D" "$r/check" "$r/native/$key.npz"
p="$r/$key-plain"
python scripts/web_plan.py "$r" "$p.npz" --style 37 --stance 520-15 --goal 460 --finish
python scripts/web_learn.py "$p.npz" "$p" --verify-only
out="$K/bc460"
python scripts/web_widths.py "$out" --fit "$p"
python scripts/web_widths.py "$out" --rollout 520-15
python scripts/web_widths.py "$out" --render
```

## 实验结果与停止条件

[逐度扫描节选](high-knee-audit.csv)中力臂单位为 mm，髌骨差值相对源样条。[候选结果](high-knee-search.csv)中 19 条完成仿真，2 条恢复，16 条跌倒，1 条超时。另有 d520 的 420 plain 在子步 5921 接触求解未收敛，无有效轨迹，单列拒绝。各组筛选条件不同，不能据此估计随机成功率。最大下降包含跌倒过程，不能当作有效蹲深。

- 文件名依次给出足跟间距、脚尖角、模板、目标下降和方法。plain 为原求解，paths 加 `--support`，cone 加 `--cone`，只在离线优化中预测足底摩擦余量。实际仿真保持原接触参数。d400、d400a 改用对应站距和脚尖角。wide 使用 440、460、480、490、500 mm。e400、ewide 在参考生成加 `--reach`，使用 460、475、485、490、500 mm。reg 用原模板 94°、相同时长、360、380、400、420 mm，不加 `--balance`。
- [独立单目标 BC](high-knee-control.csv)仅使用 520 mm / 15° 通过独立动态重放的两条示范，每条 252 个状态与兴奋对。冻结 MuscleMimic 特征做 Shepard 插值，重载后只依赖观测，输出 438 路兴奋。两次闭环的姿态、激活、下降和腿部接触与独立重放逐帧一致。403.53 和 464.52 mm 最低点均有支撑，分别有 243 / 252 和 249 / 252 个窗口满足支撑与滑移条件。后者屈膝 125.78°，髋低于膝 92.09 mm，腰椎五段屈曲变化合计约 54°，未触发腿部压缩。两条均连续站稳 0.5 秒。训练初态复现不能证明抗扰或泛化。
- 400 mm / 30° 的 510 cone 双侧平均屈膝最大 139.76°，左右腿接触峰值约 20.27 / 20.08 N，随后跌倒。也有多个无接触跌倒样本。不能把失败单独归因于腿部压缩。停止同类参考变体扫描。下一步对比 520 mm / 30° 的 480 超时与 460 成功轨迹，在真实前向仿真中优化最低点前后连续多步的兴奋，检查支撑、重心速度与起身末段。只有深屈膝、支撑制动并恢复站稳的独立重放才进入 ATG 监督集。当前没有 ATG 成功样本，未运行 ATG PPO。

## 同一模型双目标复验

将 reg 组按前述命令保存为 `$K/reg/520-15-37-400-plain` 并完成独立验证。合并 504 对样本后，用同一份权重从相同站姿分别闭环。两次均恢复，姿态、激活、重心和腿部接触与对应独立重放逐帧相同。仅给定固定的深度标量，无逐帧参考。

```bash
out="$K/shared"
python scripts/web_widths.py "$out" --fit-depth "$K/reg/520-15-37-400-plain" "$K/d520/520-15-37-460-plain"
python scripts/web_widths.py "$out" --rollout 520-15@400
python scripts/web_widths.py "$out" --rollout 520-15@460
```
