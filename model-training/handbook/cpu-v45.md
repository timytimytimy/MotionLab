# 中节指腹的独立压入对照

![指腹反力跨度](cpu-v45/probe.svg)

[实测来源](https://repositori.uji.es/server/api/core/bitstreams/0d48d1e0-0cb7-49c2-a001-7b8e8f62ddec/content)为 Pérez-González、Vergara 和 Sancho-Bru 的 2013 年研究。20 人优势手，取图 1 和表 3 中 MP 区的 11–14 点，按食指至小指排列。脚本校验版本后从附录读取各点 1 至 6 N 对应的平均位移。仓库仅保存[仿真汇总](cpu-v45/probe.csv)。

在右手张开姿态下，用直径 3.8 mm 刚性平头压头沿 MCP 屈曲方向压入中节胶囊中点，去除沿指轴分量。压头为运动学给定边界。每次固定广义速度和加速度为零，调用 MuJoCo 逆动力学，再投影原生接触力到加载轴。96 次均仅命中目标且深度误差不超过 0.00001 mm。未改变接触参数。

## 判读

- 真人增加 5 N 时，原模型四指增加 15.52–20.78 N，去附加惯量为 9.71–13.22 N，单换胶囊惯量为 6.50–8.44 N，双替换为 0.49–0.97 N。
- 每个实验加载阶梯均为 1 N。末阶力增量与首阶的比值应为 1，模型却为 0.242–0.406，同一根手指在四种配置下基本不变。只改力的统一尺度或固定偏置无法同时匹配各阶。此结论限当前压入区间。
- 真人以初次感觉接触为零点，模型以几何相切为零点。差分去除恒定力偏置，不能消除横向零点在非线性段的影响。受试者背侧支承、指腹厚度和测点配准都有不确定性。均值曲线不能解释成个体力误差分布。
- 该实验不能标定 29 mm 杠的动态滑移。后续须分别验证皮肤外形与骨间厚度、不同曲率下的受压面积和加载速率，再复测[骨杠边界](cpu-v44.md)。拒绝外推高载，禁止按能否握住 5 kg 反调刚度。

## 复现

本地安装 Poppler 的 pdftotext，下载上述公开作者稿。于 model-training 目录运行。

```bash
mkdir -p out45
python scripts/probe_mp.py "$PAPER" out45
python scripts/plot_mp.py out45/probe.csv > out45/probe.svg
diff handbook/cpu-v45/probe.csv out45/probe.csv
PYTHONPATH=scripts python -m unittest discover -s tests -p test_probe_mp.py
```

[全套回归](cpu-v45/regression.csv)共 47 个模块，179 项无跳过。测试确认诊断可复现，四种接触配置均未签收。
