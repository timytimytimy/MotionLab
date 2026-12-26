# 跨站距监督学习与起身复验

## 结果

同一个 Shepard 模型在三种训练起点完成了下蹲、制动、起身和连续 0.5 秒站稳。共 791 个样本，加载同一检查点后逐帧对比姿态、肌肉激活和重心下降与独立复验完全相同。[逐条数据](web-widths.csv)来自模型的物理闭环。两站距模型没有见过 520 mm，三站距模型包含该起点。每格只执行一次确定性回合。

|方法|280 mm|400 mm|520 mm|
|---|---|---|---|
|高斯核，两站距|超时|完成|1.82 秒跌倒|
|Shepard，两站距|完成|完成|1.45 秒跌倒|
|Shepard，三站距|240.24 mm 完成|240.32 mm 完成|240.33 mm 完成|

这验证了增加监督示范可以复现宽站距。未证明向未见站距泛化。最宽站距使用连续蹲起，另两组底部有停顿，组间差异不能单独归因于站距。最低点髋仍高于膝约 155 至 190 mm。未达到完整深蹲。本轮未微调 PPO。

## 实验口径

宽度指初始两足跟骨体原点的水平距离，外八目标每侧 15°。重心下降从各自站姿算起，关节角度为双侧相对初态的平均变化。髋膝高度差用最低重心帧股骨与胫骨体原点的平均高度相减。它是几何代理量，不能直接判定比赛深度。Web 模板 35 为合成数据，肌肉兴奋来自物理优化，没有真人肌电标签。

280、400、520 mm 参考起点平均屈髋约 21.5°、21.9°、22.4°。对称返回起点与原有站稳要求（每侧髋屈曲绝对值小于 0.35 rad）冲突。用 `--upright` 保留下降参考，起身由全身逆运动学重新求解，以原生直立姿态作为软先验，保持参考脚位和水平重心。站起后可以略高于初态。姿态仅进入离线优化目标。真实环境按原站姿重置一次，0.5 ms 积分，100 Hz 下发 438 路兴奋，无旧策略、角度锁定或额外外力。

`--finish` 允许规划使用原 300 步时限剩余的步数，每步继续求解兴奋。目标仍须在足底支撑下达到，起身连续 50 步站稳。未通过的方案不进入监督学习。独立重放只读兴奋序列，逐帧精确比较整段姿态。初始四元数在 IK 序列化后允许 2e-15 的舍入差异，物理重放不使用该容差。

## 复现

在 model-training 下运行，须有本地私有资源和 MuscleMimic 权重。输出目录须为新目录。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d "$D/widths.XXXXXX")
node scripts/web_squat.mjs "$out/web.json"
python - "$out" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
a = json.loads((d/'web.json').read_text())
a['clips'] = [c for c in a['clips'] if c['toe']==15 and c['style']==35]
(d/'subset.json').write_text(json.dumps(a))
for c in a['clips']:
    c['hold'] = 0
(d/'continuous.json').write_text(json.dumps(a))
PY
python scripts/web_reference.py "$D" "$out/subset.json" "$out/native" --depths 240 300 321 --upright
for w in 280 400; do
    python scripts/web_inverse.py "$D" "$out/check" "$out/native/$w-15-35-240.npz"
    python scripts/web_plan.py "$out" "$out/$w.npz" --goal 240 --stance "$w-15" --finish
    python scripts/web_learn.py "$out/$w.npz" "$out/$w" --verify-only
done
python scripts/web_widths.py "$out/pair" --fit "$out/280" "$out/400"
for w in 280 400 520; do
    python scripts/web_widths.py "$out/pair" --rollout "$w-15"
done
python scripts/web_widths.py "$out/pair" --render
```

## 对照说明

- 固定同样的两条示范和冻结的 MuscleMimic 特征。加 `--gaussian` 复现高斯核线性求解。训练均方根误差约 1.01e-16。400 mm 完成，280 mm 起身又失稳，3 秒时仍低于初态 116.6 mm。留出 520 mm 在 1.82 秒跌倒。
- 默认 Shepard 回归按特征距离的负四次方加权。状态恰好落在训练点时取该点标签。网络只读取当前身体观测和固定中性目标下的预训练响应。站距标识只用于选取初始姿态和评价目标。动作参考、时钟、上一轮小蹲策略都不进入回归。此方法依赖存储训练样本，主要检验示范可复现性，不代表已学会抵抗扰动。
- 负结果同样保留。模板 35 带 140 ms 停顿时，400 mm 站距的 321 mm 尝试和 520 mm 站距的 240 mm 尝试在第 300 步分别只连续站稳 27、45 步。520 mm 站距的 321 mm 尝试末步足跟位移超过 30 mm。额外试验 `--balance-load` 在离线优化代价中加入预测双足反力差，280 和 400 mm 站距尝试 321 mm 均跌倒，未作为默认配置。

## 宽站距补充与三站距复验

取消底部停顿后用相同的 109 步下蹲、97 步起身做对照。520 mm 站距在 240 mm 目标下第 265 步站稳。300 mm 目标下，280 mm 站距结束时足跟位移达 53.48 mm，400 mm 站距仅连续站稳 47 步，均不合格。额外的 520 mm 站距 321 mm 双足负荷对照在仿真第 4607 个子步接触几何未收敛，作为无效转移排除，未修改接触模型。

```bash
flow="$out/flow"
python scripts/web_reference.py "$D" "$out/continuous.json" "$flow/native" --depths 240 300 --upright
python scripts/web_inverse.py "$D" "$flow/check" "$flow/native/520-15-35-240.npz"
python scripts/web_plan.py "$flow" "$flow/520.npz" --goal 240 --stance 520-15 --finish
python scripts/web_learn.py "$flow/520.npz" "$flow/520" --verify-only
python scripts/web_widths.py "$out/three" --fit "$out/280" "$out/400" "$flow/520"
for w in 280 400 520; do
    python scripts/web_widths.py "$out/three" --rollout "$w-15"
done
python scripts/web_widths.py "$out/three" --render
```
