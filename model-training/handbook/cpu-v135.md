# CPU 135 · 全身募集与自由杆起始回放

[本机接手](../LOCAL_CODEX.md) · [总验收](pre-rl-review.md) · [分步积分复核](cpu-v135/reconstruction.csv) · [103 模块 355 项回归](cpu-v135/regression.csv) · [检查结果](cpu-v135/review.json)

**同一人的五个深蹲底部，两个模拟负重，共十个起始状态，全部可在新进程中恢复并完成 100 ms。** 固定兴奋继续到 250 ms，5 kg 有 5/5 完成，20 kg 有 1/5 完成。其余四个都在小指掌指关节外展越界时停止。这里只验证了短时物理响应，尚无自主动作成功率。未开放正式训练。

![双手和背部对自由杆的力与竖向位移](cpu-v135/forces.svg)

## 数据与实验范围

沿用 [CPU 134](cpu-v134.md) 的同一开发对象五帧，来自 [Capital University of Physical Education and Sports](https://zenodo.org/records/18399031) 的 [CC BY 4.0 光学数据](https://creativecommons.org/licenses/by/4.0/)。重定向后补手部和肩带几何，配模拟杠铃，求初始募集，输出派生量。原始动作没有这些负重测量。T4 是当前实验的定位基准，30° 和 60° 是两套肩带坐标输入，均不可直接等同于真实高杠或低杠。

## 从失败中定位问题

1. [640 条单轴记录](cpu-v135/axis.csv) 均有双向驱动，最小单轴余量约 0.128 Nm。但共享肌肉必须同时满足多轴需求。[联合优化](cpu-v135/capacity.csv) 与[对偶证据](cpu-v135/witness.csv)表明，30° 下肩带存在约 7 Nm 的联合残差。单查正负方向会漏掉这个问题。在统一最大误差后再最小化激活变化，也会让小关节的剩余误差过大。
2. 用 [16 条射线近似的内外摩擦锥](cpu-v135/equilibrium.csv) 加入杆的力和力矩平衡。双手位置与杆位固定，单侧在 12 个源坐标中求调整量。分别检查[凸包切触与原始网格](cpu-v135/seat.csv)。零间隙时 FCL 距离和碰撞标志可能不一致，另测向内、向外各 1 微米。几何筛选和动力学接触单独记录。
3. 只在第 240 帧 60° 输入上做[有限差分](cpu-v135/scan.csv)，原静态容量上下界为 12.06–12.33 kg。沿[方向](cpu-v135/direction.csv)依次试[五个候选](cpu-v135/ray.csv)。第一个同时满足 20 kg 静态内锥、向内两处命中和向外无命中的步长是 16°，实际最大坐标变化约 9.05°。固定该方向和步长复用于另四个开发帧。它不能证明跨人泛化或真人肩胛位置。
4. 单做[肩带重定位](cpu-v135/refit_5.csv)，5 kg 五次均在第一步腕部越界。只在初态逆运动学中为七个臂轴留出原有的最小余量，[2/5](cpu-v135/margin_5.csv) 完成 100 ms。再最小化归一化主动肌力增量的平方和，[5/5](cpu-v135/effort_5.csv) 完成。源关节范围、摩擦与肌力参数保持不变。
5. [全身联合求解](cpu-v135/whole.csv)同时覆盖含自由基座的 90 个广义方向、428 路肌力、双足支撑、十个手指接触、双侧肩胛接触和杆的六维平衡。静力解用于反求初始激活，逐路非线性复算，关节最大残差小于 4.6×10⁻⁹ Nm。开始积分后由 MuJoCo 自行求接触力，杆没有外加规划反力。部分通道已饱和。

## 重置缺陷与独立重放

原生肩带 `Extra.step` 在 OpenSim 滑动关节中写入肌腱长度变化率。`Bank.forces` 在下个静态起点只设位置和激活，留下上次速度。复用同一对象求解并验证会一起带入错误。改用新进程加载时，第 654 帧有 18 路肩带力不一致。修正仅在静态平衡调用中把滑动速度设为零，动态速度照旧。加入正负速度污染测试，重新生成两种负重的起始状态。旧的跨帧结果不能直接用于训练签收。

- [5 kg](cpu-v135/body_5.csv) 和 [20 kg](cpu-v135/body_20.csv) 在 0.5 ms 下各做 200 步，每次 199 步双手与背部共同接触，100 ms 杆分别下移 1.92–2.33、3.10–3.75 mm。用[轻杆](cpu-v135/history_5.csv)和[重杆](cpu-v135/history_20.csv)逐步竖直力独立积分复核高度，最大偏差低于 2.3×10⁻⁸ mm。
- 步长减半后[轻杆](cpu-v135/half_5.csv)和[重杆](cpu-v135/half_20.csv)均为 399/400 步共同接触，杆高差小于 0.094 mm，人体净冲量误差小于 7.1×10⁻⁵ Ns。仍有约 2.83 mm 的软接触重叠、足部移动和杆向下的速度，不能当作稳定站立。
- [5 kg 回放](cpu-v135/session_5.csv)和[20 kg 回放](cpu-v135/session_20.csv)各自在独立进程中对每帧保存断点、恢复并核对 20 ms 观测和事件，随后继续到安全终止或时限。20 kg 第 654、1080、1496、1911 帧分别在 208、210.5、195.5、189 ms 触发左、右、右、左小指边界。均保留原始失败。

## 重建初态

通常只需按[本机接手](../LOCAL_CODEX.md)回放。以下 Bash 命令用于重新计算，先激活该文档中的 Python 环境，将 `DN_PROBE` 设为该次输出目录下的 `dn_probe.so` 绝对路径，从仓库根目录运行。

```bash
set -euo pipefail
cd model-training
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$PWD/scripts:$PWD/tests"
D="${MOTIONLAB_PRIVATE:?}"
export TSM_DIR="$D/donors"
O="$(mktemp -d "$D/rebuild.XXXXXXXX")"
common=("$TSM_DIR" "${DN_PROBE:?}" "$D/upper" "$D/sol" handbook/cpu-v106/poses.csv "$O/start.npz")
python scripts/trc_fixture.py "${common[@]}"
for k in arm_audit static_bar seat bar_capacity whole_load; do
  python "scripts/trc_$k.py" "${common[@]}" "$O"
done
for kg in 5 20; do
  python scripts/trc_loaded_body.py "${common[@]}" "$O" "$kg"
  python scripts/trc_loaded_body.py "${common[@]}" "$O" "$kg" --verify "$O/private_$kg"
  python scripts/trc_loaded_session.py "$TSM_DIR" "$DN_PROBE" "$D/upper" "$O/private_$kg" "$O" "$kg"
done
python scripts/trc_force_report.py "$O"
python scripts/local_check.py --evidence-dir "$O"
python scripts/local_check.py --replay "$O"
```

可选对照用 `trc_loaded_start.py` 传同样的六个输入、输出目录、负重，依次追加 `--refit`、`--refit --margin`、`--refit --margin --effort`。用 `trc_priorities.py` 对比 proximal、distal、sum 三种分配顺序。这些探索不替代全身结果。

下一步先在四个失败帧分解手指源坐标、接触点与力矩，判断固定兴奋下的漂移是否由模型错误引起。把持续的主动纠偏交给策略。D0 独立校准、W0 授权动作覆盖、正式人体证据及五变体验收仍见总表。
