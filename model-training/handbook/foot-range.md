# 深蹲足踝活动范围与限位

## 321 mm 复验

free 使用 767 个样本。按预先设置的足距与朝向分别重置一次，同一份 BC 权重不读动作参考，直接输出 438 路兴奋。三次闭环的姿态、激活和下降量逐帧等于独立重放。共 15,340 个积分子步，双侧踝、距下、跖趾、膝和髋屈伸限位受力计数均为 0。各组均起身连续站稳 0.5 秒。未验证未见起点、扰动或完整深蹲。

|初态|重心下降 mm|踝全程峰值|髋全程峰值|髋高于膝 mm|
|---|---:|---:|---:|---:|
|280 mm / 30°|323.37|28.48°|119.74°|111.77|
|400 mm / 15°|321.64|29.73°|119.34°|86.82|
|520 mm / 15°|322.84|29.53°|119.66°|62.96|

## 真人参照

- 健康成人过顶深蹲使用多节段足模型，70 人进入分析。左侧平均峰值背屈在胫骨相对前足时为 30.31° ± 5.83°，胫骨相对后足时为 19.28° ± 5.90°，后足相对前足时为 10.82° ± 5.41°。这些是该任务的分段运动学统计，不能相加后当作每个人的最大允许角度。[研究方法与结果](https://www.mdpi.com/2076-3417/13/12/7285)
- 107 名大学年龄受试者做负重弓步，分性别与优势侧的平均胫骨前倾为 40.84° 至 41.55°。[负重弓步研究](https://journals.healio.com/doi/full/10.3928/19425864-20140501-01) 另一项 X 光研究测得末端负重弓步约 91.8% 的运动发生在距小腿关节，其余 8.2% 发生在更远端。该比例不能从弓步直接套用到深蹲。[Smith 等](https://pubmed.ncbi.nlm.nih.gov/31337266/)

## 模型与判读

本地 MuscleMimic 的 myolegs_chain.xml 中距小腿关节为斜轴铰链，范围 −0.698132 至 0.523599 rad。Rajagopal 对照模型 raj.osim 也采用约 −40° 到 30°。当前 438 路人体继承相同范围，另有距下关节与跖趾关节。没有独立的中足弓形变自由度。不能把跖趾弯曲当作中足弓形变，不能把整足前倾的研究值移植到单个铰链。保留 30° 作为这个版本的默认建模边界，尚无个体标定支持将其视为人群生理硬上限。

记录三类不同的量。

1. 最低点踝关节角与膝踝连线相对竖直的倾角。后者按每只脚跟骨到趾部的水平方向投影，属于几何代理，不能直接与测力或临床量角仪互换。
2. 0.5 ms 积分子步上各侧铰链峰值，使用求解后速度得到积分终点。余量取范围上界减峰值。
3. 非零关节限位反力矩的子步计数。每个子步代表 0.5 ms，乘积是累计受力时长，不代表连续受力。限位介入本身不等于错误或失败。

只比较同一个起点、同一个深度且经过独立重放的候选。优先选择双侧髋膝踝合计限位受力计数较少者，再比较三关节双侧最小屈曲余量。该排序只用于本轮离线数据选择，不改物理边界、奖励和终止标准。BC 使用冻结特征与 Shepard 插值，训练起点复现仅作为开发验收。

## 复现与数据

沿用[上一轮环境](web-ankle.md)及其 Web 模板导出。准备 37、39 两组，外八 15°，站距 280 / 400 / 520 mm。窄站距追加模板 39 外八 30°。固定下降 88、停顿 0、起身 114 个控制步。下方用 R 作为新的试验目录，D 为环境中的私有资源目录。在 model-training 下执行。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export PYTHONPATH="$D/ppo:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$(mktemp -d "$D/foot.XXXXXX")
node scripts/web_squat.mjs "$R/web.json"
python - "$R" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
for s,toe in [(37,15),(39,15),(39,30)]:
    a=json.loads((p/'web.json').read_text())
    a['clips']=[c for c in a['clips'] if c['style']==s and c['toe']==toe and (toe==15 or c['mm']==280)]
    for c in a['clips']:
        c.update(down=88,hold=0,up=114)
    (p/f'{s}-{toe}.json').write_text(json.dumps(a))
PY
for s in 37 39; do
    python scripts/web_reference.py "$D" "$R/$s-15.json" "$R/$s/native" --upright --depths 300 321
done
python scripts/web_reference.py "$D" "$R/39-30.json" "$R/toe/39/native" --upright --depths 321
for spec in 37-280-300 37-400-300 37-520-300 39-280-321 39-400-321 39-520-321 37-520-321; do
    IFS=- read -r s w g <<< "$spec"
    r="$R/$s"
    python scripts/web_inverse.py "$D" "$r/check" "$r/native/$w-15-$s-$g.npz"
    python scripts/web_plan.py "$r" "$r/$w-$g.npz" --style "$s" --stance "$w-15" --goal "$g" --finish
    python scripts/web_learn.py "$r/$w-$g.npz" "$r/$w-$g" --verify-only
done
python scripts/web_widths.py "$R/reserve" --fit "$R"/37/{280,400,520}-300
python scripts/web_widths.py "$R/long" --select-fit "$R"/39/{280,400,520}-321.npz "$R/37/520-321.npz"
for m in reserve long; do
    for w in 280 400 520; do
        python scripts/web_widths.py "$R/$m" --rollout "$w-15"
    done
    python scripts/web_widths.py "$R/$m" --render
done
```

[实测表](foot-range.csv)中无目录前缀的三行是上一轮权重在本轮审计环境中的复跑。reserve 与 long 为本轮两份闭环模型。数字目录是物理候选，失败试次不报告有效深度。每条足踝角度和峰值标为度，位移标为毫米。

窄站距足尖朝向对照使用独立的 280-30 初态。不能把同时改变的初态、几何和募集结果解释成单一变量的生理因果关系。

```bash
r="$R/toe/39"
python scripts/web_inverse.py "$D" "$r/check" "$r/native/280-30-39-321.npz"
python scripts/web_plan.py "$r" "$r/280-321.npz" --style 39 --stance 280-30 --goal 321 --finish
python scripts/web_learn.py "$r/280-321.npz" "$r/280-321" --verify-only
python scripts/web_widths.py "$R/free" --fit "$r/280-321" "$R/39/400-321" "$R/37/520-321"
for stance in 280-30 400-15 520-15; do
    python scripts/web_widths.py "$R/free" --rollout "$stance"
done
python scripts/web_widths.py "$R/free" --render
```

## 结果与取舍

- 上一轮三站距 300 mm 检查点在 15,560 个积分子步中双踝未触发限位，与原记录姿态逐帧一致。模板 39 改成 37 后同目标下，三种站距的最小踝余量从 1.21°、0.79°、0.42° 提高到 2.46°、2.05°、1.73°。髋膝高度差增加约 2 mm。这里的余量指离铰链上限还有多少，不能推断踝关节反力或损伤风险。
- 321 mm 同用模板 39，窄、中、宽站距左踝分别触发 107、0、588 个子步。宽站距改用模板 37 后左踝峰值降至 29.53°，触发 0 次。相同调整在窄站距却出现滑脚并于第 189 步跌倒，已排除该样本。
- 固定 15° 的 long 模型在三个起点均完成 321 mm，但窄站距保留 107 个子步的左踝限位受力。另一个窄站距方案保留模板 39，改用每侧 30° 外八，左踝峰值 28.48°。同时右髋峰值达到 119.74°。这条候选以更小的髋余量换取了更大的踝余量。此处没有验证人群适用性。
