# 第 53 批暂停交接（历史记录）

> **已完成恢复。** 2026-12-28 已执行本文所列补跑，五组均完成 16 轮，3,808 项复验已取回。请勿重复启动。当前结果和归档见[实验 53 结论](results/study53.md)。以下保留暂停时的记录和原始命令。

2026-12-28，北京 B 区 RTX PRO 6000。策略实验暂停，后续计时只重放冻结的实验工作量，不更新训练基线。目标仍是一套 354 路肌肉策略在不同站距和身体比例下，从站立完成一次重心下降 400–405 mm、双髋低于同侧膝、双足持续支撑、末 0.5 s 回稳的徒手深蹲。没有推力、隐藏力矩、姿态覆盖或新增限位。

## 五项状态

1. 65 种身材，训练采到 509 种组合。几何预检排除 3 项。股骨、小腿、腰段倍率范围分别为 0.92–1.08、0.94–1.06、0.85–1.15，跟距 230–430 mm。另保留 16 个开发条件。
2. 五组都从相同 68 条示范学生开始，在 354 路肌肉网络上直接做 PPO。每 40 ms 按当前状态与递归记忆重新计算。种子 7，正反配对探索标准差 0.0006，执行误差为零。底层参数确有变化，完整候选第 16 轮指令变化 RMS 为 5.49e-6。
3. 五组 76/80 轮，38,912 次尝试，151/152 个已尝试的优化周期生效。最后一组剩 4 轮、2,048 次尝试。已在实际设备读回五套策略、优化器及每套两个随机流。每组第 4、8 轮仅供复验，继续训练从 policy.pt 恢复。
4. 原学生在内层通过 94/256。以下三轮数字是无探索原生 MuJoCo 复验。没有候选超过起点。仅比较完整的同预算结果。
5. 已跑完复验的三组在新加的 256 个外层组合及 16 个开发组合均为 0。没有启用仅换站距、仅换身体、两者都换的新盲测。历史 152 项已公开，不用于选模型。

| 组别 | 轮数 | 更新生效 | 第 4 / 8 / 16 轮内层成功 | 末轮保住 68 条 | 复验进度 |
| --- | ---: | ---: | --- | ---: | ---: |
| 原 PPO | 16 | 32 | 92 / 92 / 90 | 65 | 1,584 / 1,584 |
| 有界回报、分阶段反馈与旧技能保护 | 16 | 31 | 93 / 93 / 93 | 67 | 1,584 / 1,584 |
| 去掉有界回报 | 16 | 32 | 93 / 92 / 92 | 67 | 1,584 / 1,584 |
| 去掉分阶段反馈 | 16 | 32 | 尚未汇总 | — | 已落表 438 / 1,584 |
| 去掉旧技能保护 | 12 | 24 | 未到末轮 | — | 0 / 1,584 |

完整候选相对旧 PPO 少丢 3 项，但仍丢掉原学生的 1 项，回站膝角误差 6.26°。仅凭已完成三组不能归因到单个因素。采样与评估差异另见训练记录。已完成对照和未完成组的临时断点供复现、独立复核和性能对比使用，均未发布为默认权重。

## Student 数据

已逐条核对 16 → 20 → 27 → 47 → 68 → 70 → 102 的来源。原始 16 包括参考肌肉网络对应的一条和 15 条直接命令。新增 52 条、两条 350 mm 站距下小腿长短对照、以及 32 条经独立原生复验的新动作。后 32 条全部来自内层训练条件，含 68 条学生的 26 条、编码对照的 5 条和反馈对照的 1 条。每条先完整闭环成功，再独立重放所有肌肉指令核对状态。另有 8 组实测响应，独立记录，不能算成 8 条成功示范。该清单约束后续扩充，不回写历史基线。

70 条监督下，原编码、平滑编码、仅补反馈、二者结合四组的直接示范均通过 70/70。在 14 个未直接示范的小腿长度与站距组合上分别通过 0、1、0、1 项。两个 1 是同一项，内层分别为 93、87、94、87 项。缺少提升泛化又保留原能力的证据。累计至 102 条时原分段线性特征仅能区分新增的 86 个方向中的 81 个。补充交叉投影后可全部区分。两份 102 条学生权重已拟合，独立复验只写完 42/640 行，不能据此认定已掌握 102 个动作。不要把这些闭环成功直接等同于新体型泛化。

## 恢复

以下命令供决定恢复策略实验后使用。云盘根为私有同区文件存储，单机工作目录在数据盘。恢复到未使用的新名称。先检查空间和预算。三份 tar.gz 已在另一个空目录解包并逐文件核对，分别为 530、193、18 个文件。压缩包外层也有 SHA-256。现有实例的数据盘工作副本为 `/root/autodl-tmp/motionlab/squat53`。

```bash
set -euo pipefail
M=/root/autodl-fs/MotionLab
D="$M/studies/53"
bash "$M/restore.sh" resume-53 family52-student68
source /root/autodl-tmp/motionlab/resume-53/env.sh
cd "$R"
for item in resume53 student53 benchmarks53; do
    (cd "$D" && sha256sum -c "$item.tar.gz.sha256")
    tar -xzf "$D/$item.tar.gz" --no-same-owner
    sha256sum -c --quiet "paused53/$item.files.sha256"
done
sha256sum -c <(printf '%s  %s\n' 55f5f65ca33b496054eacc8acb2509ac34bad5c0f13cb41a542203970ede941e exp/53-free/policy.pt)
```

先复原被暂停的第 5 组。使用冻结源码，载入第 12 轮状态，只跑第 13–16 轮。原生复验把未汇总的面板整组重跑，避免把缺行的部分表算作完整对照。硬件、并行归约次序和库差异可能使 GPU 轨迹不逐位相同。

```bash
export PYTHONPATH="$R/code53/src:$R/src:$R/runtime/linux:$R/runtime/pkgs"
"$PY" -u code53/src/phase_ppo.py student.pt exp/53-resumed analysis53/baseline256.csv \
  --arms free --resume exp/53-free/policy.pt --updates 16
bash inputs53/eval-ppo.sh terminal
"$PY" -u src/family_panels.py web development analysis53/free-development.csv --workers 17 \
  --model free-4 exp/53-free/step4.pt --model free-8 exp/53-free/step8.pt \
  --model free-16 exp/53-resumed-free/policy.pt
"$PY" -u code53/student53/family_panels.py web transfer analysis53/grown.csv --workers 17 \
  --model grownA inputs53/expanded.pt --model grownB exp/53-grown-B/policy.pt
```

累计数据核验还需第 52 批 `original-records`、`coverage52`、`axes52`。按各自清单校验后，原始 16 条放到 `inputs53/originals/record16`，后两份按相对路径还原。保留第 53 批新增的 `axisprobe/*/interior` 及 `visits`。将本批 `continuation` 下的脚本及清单复制到数据盘同名子目录，运行以下命令。不要使用历史冻结的 70 条清单继续增加新数据。

```bash
cp -r "$D/continuation" "$R/continuation"
"$PY" continuation/student_data.py inputs53/originals/record16 . inputs53/expanded.json audit102.json
```

重新启动训练前再核对 `paused53/checkpoints.json`、已保存的每组 `config.json`、`curve.jsonl`、独立结果和费用授权。暂停期间的临时测速产物不得参与补标签或模型选择。
