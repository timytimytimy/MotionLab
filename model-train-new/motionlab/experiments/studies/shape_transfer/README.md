# 原始 354 路人体的跨身材和站距复验

[试验结论与成本](../../../../docs/results/study64.md)。在 `model-train-new` 内使用配有 MuJoCo 3.16.0、PyTorch 和私有人体的 Python。需有第 62 组真实无参考复验的 `policy.pt` 和同目录 `native.npz`。旧的 KIT 或以前的 Student 权重不参与。以下写入全新的目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=motionlab.experiments.studies.shape_transfer
K=runs/experiments/62-hold/policy.pt
W=runs/web-source
D=runs/experiments/64-new
mkdir -p "$D"
python -m "$S.transfer" "$W" "$K" "$D/original"
python -m "$S.offset" "$W" "$K" "$D/offset.csv"
python -m "$S.derivatives" "$W" "$K" "$D/probes"
for design in axes local mixed inner
do
    python -m "$S.population" "$W" "$D/probes" "$D/$design" --design "$design" --threads 6 --horizon 4 --iterations 3 --rate .5 --reg 12
done
python -m "$S.student" "$W" "$K" "$D/student" --teachers "$D/axes" "$D/local"
python -m "$S.student" "$W" "$K" "$D/selection" --check "$D/student/policy.pt" --panels validation
python -m "$S.student" "$W" "$K" "$D/final" --check "$D/student/policy.pt" --panels held outer
```

历史结果中的 `axes2` 对应这组 `axes` 参数。需要比较 39 或 46 条示范时另设输出目录，依次追加 `mixed`、`inner` 目录。在 `--cutoff .001` 下略去不稳定的奇异方向。原始 18 条的拟合用默认截断。逐个身体独立进行原生复验，只在完整轨迹通过后记为成功。同一政策另选面板会复用同一份权重。

`transfer.cases` 固定评估条件，`population.design` 固定训练条件。只有 `diagnosis` 用于核对已经训练过的标准身体。训练、开发、最终复验按完整条件隔离。第二级检查把同一新身体的全部站距放在同一组。该试验已结束，已发表的条件不得转作下一轮盲测。
