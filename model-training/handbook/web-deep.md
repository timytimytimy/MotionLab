# 超过 321 mm 的徒手蹲起

## 参考生成与物理验收

原重定向网格终点是 321 mm。Web 原始数据仍有更深的姿态。现在可按批次最大请求深度生成网格，超过原始片段覆盖范围会报错。批量复现时使用相同深度列表，避免改变插值节点。深度目标是相对初始重心的下降量，髋膝高度差另算，负值表示髋低于膝。髋中心离地高度不能替代臀部皮肤到地面距离，未模拟坐地。

`--trunk` 在离线 IK 允许腰椎屈伸参与求解。读取当前人体的四节腰椎和腹部线性耦合，按从属关节范围反推主坐标可行区间。T12/L1 仍独立。按肩髋连线估计躯干倾斜，按耦合腰椎总活动分配代价，避免把 Web 躯干前倾全部施加给骨盆。原仿真模型、接触、力矩上限、肌肉强度和 0.5 ms 步长不变。

`--smooth` 在重心深度轴上平滑离线 IK 节点，用带界最小二乘重新满足足位、足向和重心，之后计算速度及加速度。起身末点以原生直立腰椎姿态反求站姿。在参考生成时检查全程耦合和末端主坐标。参考仅进入离线肌肉兴奋优化。真实仿真不写入参考姿态，不加隐藏关节力矩。

原有验收要求达深时双脚有支撑、回到站立后连续稳定 50 步。另核查最低重心时的髋膝高度差、最终躯干倾角和腰椎屈曲变化。早期仅恢复重心的版本出现过末帧约 50° 的腰椎累计屈曲变化，虽然能通过环境状态机，未用于最终训练。肩髋连线与五节腰椎坐标之和均为模型分析量。

## 本地复现

在 model-training 目录内使用私有数据。示范编号 37、39 是 Web 几何模板，外八角为每侧的初始目标。目标通过后按兴奋序列独立重放，再将验证过的身体状态和兴奋指令交给 BC。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
B=$(mktemp -d "$D/deep.XXXXXX")
node scripts/web_squat.mjs "$B/web.json"
python - "$B" <<'PY'
from pathlib import Path
import sys,json
b=Path(sys.argv[1])
for w,t,s in [(520,15,37),(400,30,39)]:
    a=json.loads((b/'web.json').read_text())
    a['clips']=[c for c in a['clips'] if (c['mm'],c['toe'],c['style'])==(w,t,s)]
    for c in a['clips']:
        c.update(down=92,up=114,hold=0)
    (b/f'{w}-{t}.json').write_text(json.dumps(a))
PY
for j in 520-15 400-30; do
    python scripts/web_reference.py "$D" "$B/$j.json" "$B/rise/$j/native" --trunk --smooth --upright --depths 360 380 400 420
done
```

```bash
for key in 400-30-39-400 520-15-37-380 520-15-37-420; do
    IFS=- read -r w t s g <<< "$key"
    r="$B/rise/$w-$t"
    python scripts/web_inverse.py "$D" "$r/check" "$r/native/$key.npz"
    python scripts/web_plan.py "$r" "$r/$key.npz" --style "$s" --stance "$w-$t" --goal "$g" --finish
    python scripts/web_learn.py "$r/$key.npz" "$r/$key" --verify-only
done
for g in 380 420; do
    out="$B/first"
    if [ "$g" = 420 ]; then out="$B/target"; fi
    python scripts/web_widths.py "$out" --fit "$B/rise/400-30/400-30-39-400" "$B/rise/520-15/520-15-37-$g"
    for w in 400-30 520-15; do
        python scripts/web_widths.py "$out" --rollout "$w"
    done
    python scripts/web_widths.py "$out" --render
done
python scripts/web_widths.py "$B/target" --focus 520-15
```

若保留了[前次 321 mm 闭环](foot-range.md)，可生成同一站距的三个最低点对照。

```bash
python scripts/web_widths.py "$B/milestones" --compare "$D/whole/webid/ankle/foot/free/520-15.npz" "$B/first/520-15.npz" "$B/target/520-15.npz" --labels 前次基线 耦合腰椎 更深蹲起
```

## 原生 CPU 闭环结果

冻结 MuscleMimic 特征，用 Shepard 插值对已验证样本做行为克隆。first 有 501 对样本，target 有 503 对。每份模型各重载两次，分别从两个训练初态运行，不提供相位、参考姿态或旧策略。四次闭环的姿态、激活和重心下降量均与独立重放逐帧一致。插值器能精确复现已覆盖状态，不能由此推断未见动作的成功率。本轮未做 PPO 更新。

|模型与站距、脚尖外展|重心下降 mm|髋高于膝 mm|踝限位左 / 右 ms|通过支撑检查的窗口|
|---|---:|---:|---:|---:|
|first 与 target，400 mm / 30°|402.03|+2.45|0 / 0|233 / 251|
|first，520 mm / 15°|381.03|+2.07|426.5 / 0|240 / 250|
|target，520 mm / 15°|424.34|−38.2|671.5 / 521.5|233 / 252|

[最终检查点闭环明细](web-deep.csv)。三条不同轨迹最低重心时均满足支撑条件，均完成制动、起身并连续稳定 0.5 秒。支撑窗口按每 10 ms 内全部子步判断，未通过的窗口不能直接换算为脚跟离地时间。限位时长按受力子步累计，不能表示反力矩大小。最深轨迹髋、膝屈曲峰值都接近 120°，未触发髋膝屈曲限位，双踝在 30° 处受力。暂不宣称全程稳定足压或已实现极限深蹲。

最深一次髋中心距地 371.93 mm，腰椎五节屈曲和较初态增加 42.28°，末帧只剩 0.38°。肩髋连线末帧比初态更直约 13.5°。与前次同站距比较，深度增加同时伴随更多腰椎屈曲，不能仅归因于踝背屈改善。下一轮优先寻找同深度、较少依赖关节限位且支撑连续的轨迹。

对照失败也保留。520 mm / 15° 的 400 mm 请求未在时限内站稳，400 mm / 30° 的 420 mm 请求和较快节拍（下降 88、起身 108 步）的 520 mm / 15° 的 420 mm 请求分别在约 2.83、2.74 秒发生接触几何求解不收敛。同一较快节拍的 400 mm 目标也在约 2.87 秒不收敛。无效转移不进入训练数据，不归为肌肉控制失败。几组参考同时改变了目标和技术，不能据此单独估计站距或节拍的因果效应。
