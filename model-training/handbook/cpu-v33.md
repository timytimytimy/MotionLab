# CPU 33 · 六次徒手深蹲重定向与独立胸廓检查

**D0 保持拒绝训练。** 同 CPU 18 的两名开发受试者各三次。未读封存试次，轨迹只留在本地。W0 原 354 路、固定双足离线姿态拟合，仿真没有加锁。第 32 轮全量回归 36 模块 152 项通过。新增骨盆、落足雅可比在 21 个变量上逐列做了中心差分对照。

|指标|逐时刻重新拟合|再加九个骨盆点|
|---|---:|---:|
|100 Hz 帧数|1156|1156|
|12 个原有目标点平均距离，六次等权 mm|17.01|21.45|
|拟合关节一阶差分峰值 rad/s|37.84|4.12|
|独立胸廓前倾代理 MAE，六次等权 °|11.21|21.68|
|任一有限位坐标越界的帧数|252|196|

- [逐帧重拟合](cpu-v33/ik.csv)和[骨盆版](cpu-v33/pel.csv)使用相同原始切片、相同旧解初值。每 10 ms 对原始 250 Hz 对应目标做线性插值，四元数球插值只给初值。骨盆点以组中心为原点，相对最初 50 帧模板，用根旋转预测，不规定绝对骨盆倾角，不引入速度平滑。底部与末帧偏移另列。
- [原目标回读](cpu-v33/ik_roundtrip.csv)、[骨盆版回读](cpu-v33/pel_roundtrip.csv)均经原版 MotionLib 在 50 和 100 Hz 读取。八个刚体位置最大差低于 0.00044 mm。采样点最深足底重叠小于 6e−9 mm。此项只验证离散帧，不能推出连续无穿透，未验证独立的足底压力。
- [胸廓交叉检查](cpu-v33/cross.csv)取 50 Hz 对应整数原始帧，上方胸骨柄与 C7 中点减下方剑突与 T8 中点，减去起始 50 帧参考俯仰。与模型从默认位起算的 torso 方向变化比较。四个点未参加拟合。这个比较仍受默认位配准、软组织与个体比例影响。加入骨盆后六次均变差，说明峰值下降不能作准确性证据。下一轮需统一实测和模型初始站姿，并检查胸廓与骨盆相对运动。
- 旧[节点](cpu-v33/range25.csv)、[重拟合](cpu-v33/ik_range.csv)、[加骨盆](cpu-v33/pel_range.csv)均查全部限位。汇总 near_limit 含未拟合的上肢默认位，不能当作腿部饱和率。弧度、米逐行比较，混合最小值只用于定位。超出 1e−8 计越界。骨盆版双膝 rotation2 共 183 个关节帧越界，改用供体样条在同一主角度评估仍有 179 个。髌骨 beta_translation2 为 92 和 85。不能靠裁掉越界帧或截断曲线解决。后续区分原主关节限位与转换生成的从属轴限位。

## 复跑

按 CPU 18 在私有目录准备两份 C3D、旧 planted 节点目录 SEEDS 和 W0 源码环境。在 model-training 下执行。下面每个输出目录须独立，原始和派生轨迹均不得入仓。

```bash
python scripts/d0_range.py "$MECHANICS_DIR" "$SEEDS" audit range25
for s in s001 s002; do
  python scripts/d0_refit.py "$D0_GROUND" "$SEEDS" ik "$s"
  python scripts/d0_refit.py "$D0_GROUND" "$SEEDS" pel "$s" --pelvis
done
for d in ik pel; do
  python scripts/d0_roundtrip.py "$d" "$d-canonical"
  python scripts/d0_range.py "$MECHANICS_DIR" "$d" audit "${d}_range"
done
python scripts/d0_cross.py "$D0_GROUND" ik pel audit
PYTHONPATH=scripts python -m unittest discover -s tests -p test_pelvis_ik.py -v
```

汇总 ik.csv、pel.csv 按 s001、s002 合并同名列，两个 roundtrip 文件按目录加前缀。所有结果仅用于导入诊断。
