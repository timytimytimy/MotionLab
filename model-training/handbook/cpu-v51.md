# 足底传力对惯量和接触参考量的敏感性

![受力与压入](cpu-v51/mobility.svg)

## 两个问题分别测

[瞬时响应](cpu-v51/mobility.csv)用原始宿主中立位、三个整趾角和四个胶囊最低点。在关节等式切空间保留浮动基座。质量矩阵 H 由刚体雅可比逐项核对。对点雅可比 J 求 J H⁻¹ Jᵀ，分别用 Cholesky 与直接解交叉验证，并复算动能。法向对角元倒数为该点沿竖直方向的瞬时等效质量。它不包含地面约束，不能代替足压。右侧 bofoot_col1 零趾角从原始 0.718 kg 到只去附加惯量 0.117 kg，再到两项全去 0.033 kg。

[原生动态](cpu-v51/native_0.25.csv)用带独立肩带的 436 路站立台架。沿用 CPU47 的 left_half 激励与三个窗口。按组校验初始位置、速度和 436 路激活逐项相等。在相同初始化后对所有组重新调用 mj_setConst，包括原模型。由此与 CPU48 原流程有约千分之几牛的差异。未改变接触参数。

1. 只在距骨、跟骨、整趾三个部位对照取消编译惯量下限和去除踝、距下、跖趾轴附加惯量。用 [1](cpu-v51/native_1.csv)、[0.5](cpu-v51/native_0.5.csv)、[0.25](cpu-v51/native_0.25.csv) ms 复测。
2. 另在 [1](cpu-v51/cross_1.csv) 与 [0.25](cpu-v51/cross_0.25.csv) ms 将跟骨和整趾的 body_invweight0 在两端间交叉置换。交叉组人为打破参考量与质量矩阵的对应关系，仅用于识别因果，不接入训练。
3. 0.25 ms 首窗原模型 891.55 N，双替换 734.00 N。只在原惯量上置换接触参考量就降至 747.38 N，反过来保留双替换惯量但恢复参考量回到 886.71 N。30 ms 峰值接触压入也随参考量移动。接触参考量解释了这次对照的大部分差异，不能推断两因素线性可加，更不能把旧参考量写死。

## 结论与复现

手和足都观察到原生接触响应依赖惯性参考量。先以独立的材料加载数据建立力与位移的对应，再核对身体变体下相同材料的传力。保留摩擦、支撑冲量和步长复测，禁用交叉组作为修复。此处仍是旧整趾，没有替换为四段足。短时全开激励不评判站立能力。

```bash
mkdir -p out51
export OPENBLAS_NUM_THREADS=1
python scripts/foot_mobility.py out51
for h in 1 0.5 0.25; do python scripts/foot_native.py "$TSM_DIR" "$DN_PROBE" out51 "$h"; done
for h in 1 0.25; do python scripts/foot_native.py "$TSM_DIR" "$DN_PROBE" out51 "$h" cross; done
python scripts/plot_mobility.py out51 > out51/mobility.svg
diff -ru --exclude regression.csv handbook/cpu-v51 out51
```

[回归](cpu-v51/regression.csv)共 54 个模块 202 项无跳过。前三个新增检查覆盖解析质点、奇异质量拒绝和 96 个响应样本。全量回归包含 CPU49 的 FOOT_OSIM 与 FOOT_LIG 环境变量。
