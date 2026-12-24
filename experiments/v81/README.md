# V81 的复现实验

在分支根目录执行，Node 24、Python 3、Bash 和完整构建依赖。V80 检出在独立目录。生成的逐帧指纹和临时参考插桩仅用于本地比较。

```bash
set -eu
out=$(mktemp -d)
v=experiments/v81
npm ci
git worktree add --detach "$out/v80" 305215ebe7235864440f5b22e24091e1ce810871
(cd "$out/v80" && npm ci)
bash "$v/run.sh" "$out/v80" "$out/original" baseline
bash "$v/fixed.sh" "$out/v80" "$out/base2"
bash "$v/run.sh" . "$out/fast" level2
bash "$v/run.sh" . "$out/final" promoted
python "$v/check.py" "$out/original" "$out/final" "$out/base2" "$out/fast"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
node "$v/speed.mjs"
git worktree remove "$out/v80"
```

- baseline 保留 V80 原始求解。fixed.sh 只修改临时副本，保留原始接触与物体逆动力学，在募集反馈前截取结果。屈肘的旧实现把净力矩写在募集函数里，因此保留旧函数，比较时只取其净载荷。
- 每个动作包使用全部非自定义预设，重复三个体型、每次 61 帧。对关节姿态、器械、时序、逆动力学、完整募集与诊断分别按字段排序，对 JSON 计算摘要。不含缓存元数据。JSON 不区分正负零，缺失值和非有限数的序列化也有局限。独立单测还使用严格对象比较。
- promoted 依次请求 L1、L2、L3、L4，检查 L1 和 L2 姿态、L3 的接触及募集与 L4 的一致性，再由 check.py 检查 L4 对 V80 和 L2 对原始逆动力学。额外可执行 fixed 模式核查关闭反馈后的 L4。
- speed.mjs 使用完整构建的实际 Worker 包，Node 线程加载，按动作预热，切换轨迹清除缓存，逐次检查命中层级。记录三次中位数，包含消息和复制，排除生成轨迹、启动、渲染及主线程比较表生成。计时结果依硬件和负载波动。

另可用 V80 原始记录复核接触模式差异。在移除工作树前执行下列命令，或直接复用 V80 验证的 all 文件。

```bash
(cd "$out/v80" && node experiments/v79/record.mjs > "$out/replay")
node experiments/v81/contact.mjs "$out/replay"
```
