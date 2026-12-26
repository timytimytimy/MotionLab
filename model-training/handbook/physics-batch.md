# 徒手蹲起的 GPU 物理并行

当前优先缩短同一个抗扰 PPO 实验的用时。保持 438 路肌肉、0.5 ms 子步、100 Hz 控制、奖励 A、种子 7 和原终止规则。先比较耗时与轨迹，再研究奖励与步数。历史结果沿用[首轮测速](ppo-throughput.md)计时范围。控制步与物理子步相差 20 倍。

## 批量人体与 PPO

同一个策略从平台已有的 `initial.zip` 开始，每个世界独立采样。默认奖励 A，种子 7，40 mm 重心下降，起身稳定 50 个控制步。原脚本 `dip_train.py --backend cpu` 使用原生物理与 Newton，`--backend cuda` 只把投影交给 GPU。原有不传选项的调用保留 reference 行为。新增 `dip_batch_train.py` 对整批物理选择 `--backend cpu|cuda`，用 `--device cpu|cuda` 独立指定 SB3 更新设备。CPU 张量版便于排错，日常 CPU 实验仍用原生版。切换设备时须重建环境并加载对应平台的库。

参考 [Isaac Gym](https://arxiv.org/abs/2108.10470) 的设备内张量传递、[MJWarp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html) 的计算图和 [mjlab](https://github.com/mujocolab/mjlab/blob/main/docs/source/architecture_overview.rst) 的任务与仿真分层。直接换原生 step 会漏掉下文测出的膝投影和肩胛压缩。保留同一人体、材料参数和接触规则。

1. 重置时导出模型。批量前向运动学、438 条肌肉路径与力臂、绕行和移动点、刚体质量矩阵、偏置、足地摩擦锥与双侧肩胛网格距离进入设备。416 路使用原 Millard 内核，22 路按 OpenSim 曲线做 Hermite 插值。腕部逆映射和膝部切线每步重算。初版固定切线曾在首个 10 ms 产生约 9×10⁻⁵ 的最大速度差。
2. 批量 LU 和接触迭代录入 CUDA Graph。每轮几何修正复用上次加速度。一个三角面的任意点位移都不超过三个顶点的最大位移。只有旧距离下界减去这个位移仍大于当前已知上界，才跳过此面。按残差、功率、离散间隙与接触能量检查每路，失败的候选从步前状态单独重求，禁止放宽物理阈值。
3. 策略、募集、20 次物理子步、观测、奖励、终止、扰动都以设备张量计算。原有有界二次募集目标改用对偶 Newton。第一轮有 2 路跨越边界时未收敛，剔除后仅 2110 步。加入对偶目标回溯后重测。只对有效完整回合执行 SB3 更新。每子步仍有重试索引同步，每批末仍回传缓冲区供 SB3 和存档使用。
4. 当前范围限于徒手、原始观测布局、线性兴奋映射和 0.5 ms。超出支持范围、出现非足部接触或未收敛的回合排除。对照只覆盖已有 40 mm 初值，未覆盖全部失衡终止、独立逆动力学检查和更深动作。保留原生环境作复核，禁止据此宣称学会完整深蹲。

在下文的私有肌肉库已编译、BASE 含 decoder.npz、initial.zip 和首回合原始观测时运行。每个训练目录必须新建。

```bash
nvcc -arch=sm_80 -std=c++17 -O3 --fmad=false -Xcompiler -fPIC -shared scripts/dip_geometry.cu -o "$O/geometry.so" -lcublas
python scripts/dip_geometry_check.py "$BASE" "$O/geometry.so"
python scripts/dip_batch_check.py "$BASE" "$O/geometry.so" --muscle "$O/muscle.so" --graph --worlds 18 --steps 132 --corrections 3
python scripts/dip_batch_train.py "$BASE" "$O/batch18" "$O/geometry.so" --backend cuda --device cuda --muscle "$O/muscle.so" --worlds 18
python scripts/dip_train.py "$O/batch18" --verify
```

CPU 复核时在本机用 `clang++ -x c++ -std=c++17 -O3 -shared -fPIC scripts/dip_geometry.cu -o "$O/geometry.so"`。两个检查脚本传 `--device cpu`，去掉 `--graph` 和 `--muscle`，先用单路。训练脚本传 `--backend cpu --device cpu`，去掉 `--muscle`。


### 本轮 A800 结果

| 路径 | 有效控制步 | 采样秒 | 含更新和存档秒 | 含初始化总秒 | 总步/秒 |
|---|---:|---:|---:|---:|---:|
| 历史原生 CPU Newton，18 进程 | 2373 | 见历史日志 | 见历史日志 | 52.48 | 45.22 |
| 批量 cuBLAS，18 路 | 2373 | 36.78 | 36.99 | 45.30 | 52.39 |
| 批量共享内存，18 路 | 2373 | 30.67 | 30.87 | 39.01 | 60.83 |
| 批量 cuBLAS，126 路 | 16630 | 70.95 | 71.62 | 79.65 | 208.78 |
| 批量共享内存，126 路首轮 | 16630 | 61.62 | 62.28 | 70.63 | 235.44 |
| 批量共享内存，126 路两轮累计 | 33289 | 123.15 | 124.92 | 133.28 | 249.77 |

原生 CPU 和张量 CPU 可分别运行。本机张量 CPU 六路 789 步用时 55.86 秒，存档复算通过。A800 18 路、126 路和本机 CPU 的复算均按原设备和批量执行策略推理，要求动作逐值一致，再用 SB3 重做每轮更新并逐个核对策略参数。跨设备逐条推理曾出现 1.19×10⁻⁷ 的浮点差异。

CPU 计时含启动工作进程，从创建主模型后开始。GPU 总时间含导出与录图，从载入初始模型前开始。均不含命令行导入、库编译及事后复核。CPU 为此前同类型主机历史单次测量。126 路扩大了更新批量，只比较吞吐，不外推收敛时间。短程实验使用已有 40 mm 策略和 0、±3、±6 N 的 50 ms 水平扰动。不得外推到 120 mm。

18 路的种子、扰动、动作、回合长度和结束原因与 CPU Newton 逐一相同，均恢复站立。峰值重心下降最大差 0.00587 mm，策略观测最大绝对差 0.000563，单步奖励最大绝对差 0.000156。两种有界优化求解器和肩带曲线的误差会累积，保留数值差异。另用完全相同的肌肉兴奋驱动，第一版计算图 256 路同输入连续 2640 子步末态速度分量最大绝对差 5.55×10⁻⁷。最终共享内存版另测 18 路 2640 子步，末态位置和速度分量最大绝对差分别为 6.76×10⁻⁸ 和 5.59×10⁻⁷，接触储能加做功的最大正值 2.46×10⁻¹¹ J。固定兴奋回放与其他任务重叠，不用于计时。

126 路单步分段计时中，8 次 LU 调用约占 9.44 / 25.25 ms。对 121 维单右端方程，用每个世界一个线程块在共享内存内求候选解。非正主元、非有限值或残差不合格都要重算。共享内存不足时保留 cuBLAS，重试路径使用带主元的批量 LU。CPU 使用原生线性代数。

### 更新后的策略复核

训练第二轮的扰动扩大到 ±4、±8 N。两个采样批次均 126/126 恢复。训练中的小扰动与留出测试的方向、起始时间和幅度分开报告。保存后用原生 CPU Newton 冻结评测 7 个留出工况。GPU 复测得到相同的成功、超时、无效分类和结束步数。原生引擎进一步定位无效轨迹涉及的关节，批量后端目前只报告无效标记。无扰动仍能恢复，峰值重心下降从 42.77 变为 43.15 mm。整体恢复数从 4/7 降到 3/7。+15、+20 N 仍超时，−20 N 仍腰椎越界，−15 N 从恢复变为腰椎越界。固定场景单次结果不能证明统计趋势。保留初值为对照，暂不替换主策略。下一组实验固定总样本量，比较每批更新间隔、扰动覆盖和策略变化。继续复核越界轨迹，不用额外约束或隐藏控制修正。

```bash
python scripts/dip_batch_train.py "$BASE" "$O/batch126" "$O/geometry.so" --muscle "$O/muscle.so" --worlds 126 --rounds 2
python scripts/dip_train.py "$O/batch126" --verify
python scripts/dip_train.py "$O/batch126/policy-2.zip" "$O/native" --backend cpu --evaluate --workers 7
python scripts/dip_batch_train.py "$O/batch126" "$O/frozen" "$O/geometry.so" --muscle "$O/muscle.so" --evaluate "$O/batch126/policy-2.zip"
```

## 早期混合后端对照

| 同一 A800 实例，18 个工作进程 | 控制步 | 秒 | 步/秒 |
|---|---:|---:|---:|
| 原 CPU，前次记录 | 2373 | 76.57 | 30.99 |
| CPU 直接求解 | 2373 | 56.47 | 42.02 |
| CUDA 求解，逐批调用 | 2373 | 66.48 | 35.69 |
| CUDA 求解，复用计算图 | 2373 | 63.46 | 37.40 |

另测 6 进程 789 步，直接求解 50.21 秒，逐批 CUDA 57.53 秒。五次均用 CPU 更新 PPO，均完成存档复算。与原 18 进程首轮对应样本比较，动作相同，原始观测最大绝对差 1.20×10⁻⁶ 以内，逐步奖励差小于 8×10⁻¹¹。单次短测，部分时间与其他准备或测试任务重叠。样本来自已有 40 mm 初值，不能据此判断新策略学会了蹲起。

本机 6 进程两轮 1583 步从 93.72 秒降至 57.35 秒，12 进程一轮 1579 步从 81.67 秒降至 60.52 秒。首轮可复用的最快云端配置是直接求解、18 进程、3 份采样。加大批量会改变每次更新的数据量，学习对照必须匹配批量。

## A800 在线肌纤维和摩擦锥求解

保持同一个 18 进程、18 回合、2373 控制步的任务。每组独立从已有策略初始化，含一次 PPO 更新。表中 GPU 利用率是每 200 ms 采样的 nvidia-smi 整个进程期间的中位数，含启动及退出。不同实验没有按利用率配平工作量。计时采用训练日志中的 seconds，与前表一致。

| 本轮方案 | 耗时（秒） | GPU 利用率中位数 | 说明 |
|---|---:|---:|---|
| cones | 92.50 | 90% | 全部 85570 次投影请求送 CUDA，含四次修正 |
| hybrid | 57.80 | 0% | CPU 先求解，11515 次送 GPU，17 次原始回退 |
| direct | 54.72 | 0% | 向量化激活，保留原求根回退 |
| newton | 52.48 | 0% | CPU 用原生接触 Hessian 修正，零回退 |
| hybrid 加 CUDA 肌纤维 | 61.85 | 5% | GPU 求 47460 组 416 路纤维状态与张力，11515 次接触修正，零回退 |

另两次并发运行存在 CPU 争用，newton 用时 88.60 秒，hybrid 加肌纤维用时 91.57 秒，未列入比较。七次均通过训练存档重载复算。与原始参考回合逐条比对，动作和终止原因完全相同，原始观测最大绝对差小于 1.04×10⁻⁶，逐步奖励差小于 1.74×10⁻¹⁰。单轮不足以证明长期训练收敛。保持原参考路径为默认值。

**实际瓶颈。** cones 的 19901 批平均仅 4.30 个方程，GPU 中位利用率 90%，平均 75.49%。重复对简单状态迭代增加耗时。在线 GPU 肌纤维版平均利用率 25.41%，峰值 87%。每个子步要等 CPU 计算肌肉长度、力臂、额外 22 路力、接触几何和最终复核。下一步应把姿态到几何的计算留在设备上，减少跨设备同步。以完整回合耗时决定是否使用新路径。

**单模块对照。** 取真实 40 mm 蹲起中的不同起点，固定来自回放的肌肉长度与兴奋序列。2048 路各连续推进 20 个子步，438 路末激活、416 路末纤维长度、每步张力与求解残差对照 CPU 最大差均为零，首测约 356 万组/秒，GPU 峰值 100%。另取 1024 个真实子步，使用收敛后的肩胛几何与当前膝投影。四轮摩擦锥修正将残差合格数从 899 提升到 1024，速度最大差 1.34×10⁻¹³ 以内，约 3.84 万组/秒。两组均未测完整闭环。原生 Warp 测试仍不具备训练等价性。

**复跑本轮实验。** 在数据盘已激活的实验环境中执行。CORE 指向与 CPU 同一份 DiffNeuSim 私有头文件根目录。使用空目录 O，BASE 与 C 同上。缓存包含私有数据，换模型、输入、时步或实现后请换目录。

```bash
nvcc -arch=sm_80 -O3 --fmad=false -std=c++17 -DD16_X14_MILLARD \
  -I"$CORE" -I"$CORE/include" -I"$CORE/soft" -shared -Xcompiler -fPIC \
  scripts/dip_muscle.cu -o "$O/muscle.so"
python scripts/dip_resident.py "$BASE" "$O/muscle.so" "$O/capture.npz"
python scripts/dip_projected.py "$BASE" "$O/projection.npz"
for p in newton direct cones hybrid fibers; do
  mode=$p
  extra=()
  if [ "$p" = fibers ]; then
    mode=hybrid
    extra=(--fiber-cuda "$O/muscle.so")
  fi
  python scripts/dip_train.py "$C" "$O/bench-$p" --physics "$mode" "${extra[@]}" --workers 18 --replicas 3 --rounds 1 || exit 1
  python scripts/dip_train.py "$O/bench-$p" --verify || exit 1
done
```

## 物理方程及边界

原始 640 子步剖析中有 152743 次残差计算。新路径先求固定接触分支的双精度投影方程，计入隐式肩胛压缩。用 MuJoCo 原生约束力重算完整非线性残差，小于 10⁻⁹ 才接受，否则交回原求根器。继续执行几何迭代、逆动力学、功率与动量检查。18 进程直接求解的 85570 次请求中 11515 次回退。未更改人体、接触或策略。reference 仍为默认复验路径。

CUDA 通过共享内存接收各环境方程。16 组以内复用计算图，更大批次走普通 CUDA 调用，避免当前库在 32 组捕获时出错。离线 1024 组真实候选方程常驻 GPU 时约 14.83 万组/秒，与 CPU 直接解最大绝对差 1.78×10⁻¹⁰ 以内。在线计算图版 85569 组分了 58899 批，平均仅 1.45 组。肌肉、几何、原生复核和积分仍在 CPU，每次求解都要等待返回。继续加速需要将连续子步放在 GPU。

## 复跑

在数据盘按[交接说明](../LOCAL_CODEX.md)准备平台原生初值 C、输出目录 O 和前次种子 7 的六进程基线 BASE。使用全新输出目录。当前 cuda 选项运行计算图版。

```bash
python scripts/dip_device_bench.py "$BASE" --device cuda
for p in direct cuda; do
  python scripts/dip_train.py "$C" "$O/$p" --physics "$p" --workers 18 --replicas 3 --rounds 1 || exit 1
  python scripts/dip_train.py "$O/$p" --verify || exit 1
done
```

## 常驻 GPU 的原生引擎实验

在数据盘隔离依赖，不覆盖 CPU 环境。MuJoCo 3.6.0，配合下列原版软件可复现。先前 Warp 1.20.1 出现编译错误，隔离修补版只用于定位，未采用其数据。64 路曾触发 CUDA 访问错误，原因未定，复跑仅覆盖通过的规模。

```bash
python -m pip install --target "$O/warp" --no-deps mujoco-warp==3.6.0 warp-lang==1.12.0
PYTHONPATH="$O/warp:$PYTHONPATH" WARP_CACHE_PATH="$O/cache" python scripts/dip_warp_bench.py "$BASE"
```

从第一条 40 mm 回放第一子步取肌肉施力后的状态。先对照下一步广义速度，再复制相同初态，固定输入测 20 次原生 step。计时排除编译、复制、策略和奖励。256 路两次为 14471、14500 子步/秒，1024 路为 22859、23329 子步/秒，末态有限。每路首步 8 个接触、69 行约束。首步广义速度最大绝对差按各坐标原单位统计，GPU 对原生 CPU 不超过 1.69×10⁻⁶，原生 CPU 对项目为 0.00211091，GPU 对项目约 0.00211117。

差异在原生 CPU 即可复现。原生 step 不执行项目的膝耦合投影、肩胛隐式压缩和专用积分。该对照未分解各项贡献。仅复制一次载荷也没有持续计算 438 路肌纤维和激活动力学。禁止将这些样本送入 PPO，不能把上述子步速度换算为训练加速比。

批量后端已接入项目投影和肌肉动力学，详见页首。异常终止和更深动作仍须与原生环境交叉验证。
