# 踝背屈、屈膝与蹲幅对照

## 300 mm 共享模型结果

[闭环实测](web-ankle-deep.csv)使用三条独立复验通过的示范，共 778 对状态与兴奋指令。冻结 MuscleMimic 特征，沿用 Shepard 监督回归。保存再加载同一权重，三次闭环的姿态、激活与重心下降逐帧等于各自示范。均在无目标姿态输入的情况下连续站稳 0.5 秒。固定训练起点各一次，未验证新站距或扰动，未做 PPO 更新。仍为部分蹲。

|足跟间距 mm|下降 mm|踝背屈|屈膝|屈髋|最小踝余量|最小膝余量|髋高于膝 mm|
|---|---:|---:|---:|---:|---:|---:|---:|
|280|301.23|28.1°|98.3°|115.4°|1.21°|21.35°|128.45|
|400|300.55|28.5°|99.8°|114.7°|0.79°|19.67°|109.43|
|520|300.42|28.3°|100.5°|114.5°|0.42°|18.41°|86.36|

## 比较方式

沿用原生 438 路物理人体、mesh-normal-v2、同一初始脚位和足跟支撑标准。每侧外八目标 15°。身体状态按 100 Hz 记录，力学积分 0.5 ms。先在 Web 选取两种小腿前倾模板，固定下蹲 0.99 秒、无停顿、起身 0.95 秒。模板编号描述 Web 几何参数，并非仿真关节目标角。经 IK、逆动力学、肌肉募集、反解和短窗轨迹优化生成兴奋。只有从站立独立重放整段指令且精确复现、连续 50 步恢复站稳才可进入 BC。未改 ROM、肌肉强度或接触参数。未读取旧策略。

角度在重心最低帧按左右平均报告。旧表给出相对各自初始姿态的增量，本次另给模型坐标角度。活动余量按两侧所有记录帧中距各自上限最近的一次计算，并非物理子步接触计数。膝前移相对于同侧踝及其初始位置。髋膝高度差是骨段体原点几何代理。

400 mm 站距下，旧模型下降 240.3 mm 时踝背屈 23.5°、屈膝 84.9°。宿主模型正向上限分别为 30°、120°。该次蹲幅受示范目标直接影响。重定向的同一深度 300 mm 下，35 换成 39 后双侧平均踝背屈从 25.5° 增至 27.9°，屈膝从 97.1° 增至 99.9°，屈髋从 118.5° 降至 114.6°。321 mm 下模板 39 的 IK 髋屈约 119.1°、踝背屈 28.4°，两者余量已小，不能据此断言完整蹲不可达。模板会同时改变躯干前倾、髋后移与膝前移，不能把差异单独归因于踝。

## 同站距闭环对照

[实际模型输出](web-ankle-ab.csv)均为足跟间距 400 mm。两组各三条示范，另两条均来自模板 39 的 280、520 mm 站距 270 mm 动作。两组只置换中站距示范。实际样本数因恢复时间相差一步。两组在相同起点都复现了 300 mm 目标。上轮 240 mm 的节拍也不同，只作为历史参照。

|模型|样本数|重心下降 mm|踝背屈|屈膝|屈髋|膝前移 mm|髋高于膝 mm|
|---|---:|---:|---:|---:|---:|---:|---:|
|上轮基线|791|240.32|23.5°|84.9°|106.5°|135.7|175.5|
|原模板|759|300.56|26.2°|96.9°|118.6°|152.3|113.8|
|膝前移模板|758|300.36|28.5°|99.7°|114.8°|165.8|109.2|

模板 39 在此条件下让髋最小余量从 1.32° 增至 4.83°，踝最小余量从 3.38° 降至 0.84°，膝仍有 19.73°。更大膝前移改变了分工，对髋相对膝高度只改善约 4.6 mm。后续按实际髋膝高度与站稳验收，不把最大化踝背屈作为单独目标。

## 复现

在 model-training 下运行，使用与[前次试验](web-widths.md)一致的私有环境。旧模型仅用于渲染对照。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
A=$(mktemp -d "$D/ankle.XXXXXX")
node scripts/web_squat.mjs "$A/web.json"
python - "$A" <<'PY'
from pathlib import Path
import sys,json
p=Path(sys.argv[1])
for s in (35,39):
    a=json.loads((p/'web.json').read_text())
    a['clips']=[c for c in a['clips'] if c['style']==s and c['toe']==15]
    for c in a['clips']:
        c.update(down=99,hold=0,up=95)
    (p/f'{s}.json').write_text(json.dumps(a))
PY
for s in 35 39; do
    python scripts/web_reference.py "$D" "$A/$s.json" "$A/$s/native" --upright --depths 240 270 300 321
done
for spec in 35-400-300 39-400-300 39-280-270 39-520-270; do
    IFS=- read -r s w g <<< "$spec"
    r="$A/$s"
    python scripts/web_inverse.py "$D" "$r/check" "$r/native/$w-15-$s-$g.npz"
    python scripts/web_plan.py "$r" "$r/$w-$g.npz" --style "$s" --stance "$w-15" --goal "$g" --finish
    python scripts/web_learn.py "$r/$w-$g.npz" "$r/$w-$g" --verify-only
done
for s in 35 39; do
    m=control
    if [ "$s" = 39 ]; then m=progress; fi
    python scripts/web_widths.py "$A/$m" --fit "$A/39/280-270" "$A/$s/400-300" "$A/39/520-270"
    python scripts/web_widths.py "$A/$m" --rollout 400-15
done
for w in 280 520; do
    python scripts/web_widths.py "$A/progress" --rollout "$w-15"
done
python scripts/web_widths.py "$A/progress" --render
python scripts/web_widths.py "$A" --compare "$D/whole/webid/wide/three/400-15.npz" "$A/control/400-15.npz" "$A/progress/400-15.npz" --labels 上轮基线 原模板 膝前移模板
```

## 单独调整节拍

为隔离节拍的影响，保持模板 39、足位、目标和求解器不变。对比 99 / 95 和 88 / 114 个控制步的下降 / 起身，两者都无停顿。前者 300 mm 的窄、宽站距在第 300 步超时，窄站距末步足底支撑不合格，宽站距末步跟骨位移 33.88 mm。后者三条分别在第 243、243、292 步完成。两段时间同时变化，不能据此区分加快下降与放慢起身各自的贡献。300 mm 的成功说明原关节范围容许此动作。

```bash
python - "$A" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/'39.json').read_text())
for c in a['clips']:
    c.update(down=88,up=114)
(p/'return.json').write_text(json.dumps(a))
PY
r="$A/return/39"
python scripts/web_reference.py "$D" "$A/return.json" "$r/native" --upright --depths 300
for w in 280 400 520; do
    python scripts/web_inverse.py "$D" "$r/check" "$r/native/$w-15-39-300.npz"
    python scripts/web_plan.py "$r" "$r/$w-300.npz" --style 39 --stance "$w-15" --goal 300 --finish
    python scripts/web_learn.py "$r/$w-300.npz" "$r/$w-300" --verify-only
done
python scripts/web_widths.py "$A/deep" --fit "$r/280-300" "$r/400-300" "$r/520-300"
for w in 280 400 520; do
    python scripts/web_widths.py "$A/deep" --rollout "$w-15"
done
python scripts/web_widths.py "$A/deep" --render
```
