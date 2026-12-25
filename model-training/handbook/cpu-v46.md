# 100 Hz 全身交互与回放对照

[Session](../scripts/body_session.py) 复用原生物理循环，在读入下一个动作前暂停。一次 reset 只初始化一次人体、肌纤维、肩带和支撑记录器。下一个 step 保留动力学历史。只用于 CPU 诊断，不生成训练奖励。

```python
from pathlib import Path
from body_session import Session

s = Session(Path(folder), lib, ms=0.5, windows=3)
try:
    obs = s.reset()
    labels = s.names
    while True:
        action = obs["activation"].copy()
        obs, invalid, truncated, info = s.step(action)
        if invalid or truncated:
            break
finally:
    s.close()
```

- 动作按 labels 顺序给出 416 路基础肌肉和 20 路肩带激励，长度、数值或上下界错误在进入物理循环之前拒绝。每个周期 10 ms。当前激活用于当前子步肌力，激励作用于下一子步激活。
- 观测只含 qpos、qvel 和当前激活的独立副本。没有示范、时钟、未来动作、教师状态。不能直接当作 WM 完整状态，尚缺肌纤维内部状态、接触历史与可恢复快照。info 仅供审计，不得拼接到学生输入。
- 沿用原台架骨盆高度偏移超过 15 cm 的中止保护。invalid 为真时丢弃该段，不能生成任务失败惩罚。truncated 只表示用完窗口。两者都要求重置。异常关闭本次会话。完整窗口的左右支撑数据覆盖全部子步。
- 本轮是站立短测试。未接杠铃、深蹲奖励、成功判定或策略更新。静态初始化的激活不属于示范动作。仍需独立检验跨步长误差和长时稳定性。

## 核验

[对照表](cpu-v46/session.csv)使用 1、0.5、0.25 ms 步长，每组执行三个窗口，第二窗口同时反转基础和肩带的首路激励，第三窗口用刚观测到的激活。把实际指令按完全相反的列顺序和名称重新送入离线接口。九个窗口末的姿态、速度、436 路激活逐元素相同，左右支撑汇总全字段相同。另从 2da5c415 提取未改动的 native_contact、combined_drive 和 excitation 作离线端，重复后 CSV 一致。这验证了调度与映射，两端仍共享同一人体动力学。

不同步长之间有可见差异。第二窗口肩带首路激活变化从 0.63485 降至 0.61186。禁止把同一步长的完全复现解读为已经收敛。

```bash
mkdir -p out46
OPENBLAS_NUM_THREADS=1 python scripts/session_check.py "$TSM_DIR" "$DN_PROBE" out46
diff handbook/cpu-v46/session.csv out46/session.csv
PYTHONPATH=scripts python -m unittest discover -s tests -p test_body_session.py
```

## 指腹的几何交叉检查

[几何范围](cpu-v46/pad.csv)复用[压入实验](cpu-v45.md)的中节胶囊切平面和方向，求直径 3.8 mm 平头沿该方向首次碰到本节骨网格的位移。对全三角面按投影包围盒与圆盘的相交可能性保守筛选，递归四分，取保留面中最浅点为下界。另用 MuJoCo mj_rayMesh 从圆心与 19 圈各 180 个位置发射射线，以最近命中为上界。只取轴线会高估可用位移。

四指的下界约 5.798、7.336、7.439、6.061 mm。所有上下界宽度小于 0.003 mm。24 个实测平均位移都小于对应下界。当前模型的压头没有触及该节骨网格，不能把静态反力异常归因于压头碰骨。这个距离由代理胶囊和网格决定，不代表真实皮肤厚度，也不能解除动态握杠越界。

```bash
python scripts/pad_depth.py "$PAPER" out46
diff handbook/cpu-v46/pad.csv out46/pad.csv
PYTHONPATH=scripts python -m unittest discover -s tests -p test_pad_depth.py
```

[回归清单](cpu-v46/regression.csv)含 49 个模块 185 项，无跳过。对照包括三角面覆盖圆盘而顶点都在外部的反例，以及输入错误、重置、观测隔离和终止后禁止继续推进。
