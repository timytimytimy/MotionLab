# MotionLab Benchmark · V82–V87

[范围与结果](../../docs/V87.md)　[公共数据与 RLU 路径](../v79/README.md)

在仓库根目录使用 Bash、Node 24、Python 3、OpenSim 4.6、MuJoCo 4.2、SciPy、NumPy 和 ezc3d。将 RLU、S1、S2 指向本地的 RajagopalLaiUhlrich2023.osim 及两个 GroundLink 目录，每个目录只放本次深蹲的 2、3、4 号 C3D。无需个人测力记录。原始数据与临时轨迹留在仓库外。

```bash
npm ci
out=$(mktemp -d)
export V81="$out/v81"
git worktree add --detach "$V81" b82d91dd426425eef92e4db5aa5926971554a291
(cd "$V81" && npm ci)
bash experiments/v87/check.sh "$out" | tee "$out/run.log"
```

- 快速检查可用 `node --test tests/v87.test.mjs`。单独运行 `node experiments/v87/science.mjs` 可看到外部趋势不一致的项目。
- compare 和 residual 按动作、体型、预设、帧号配对。分别检查完整历史、部分解和继承部分解的可解帧。严格检查相同输入、无新增失败、无腹壁虚功超差。残差范数是力矩向量的欧氏范数。
- wall 在每个固定接触的动态盒内做独立线性规划。先固定腹壁虚功，再最小化最大力矩误差。screen 按约束族做静态消融，只查可行性，不改变线上模型。
- evidence 核对 OpenSim、MuJoCo、HiGHS 和真实试次数量。science 列出外部研究对照，方向相反、量纲不对应或不同人群均需人工复核。脚本正常退出只表示工程检查通过。
- v87promoted 和 v87cold 都包含肌肉、组织、历史状态、诊断和反力指纹。速度测试应单独运行，避免并发负载。完整实验需要数分钟到数十分钟。
