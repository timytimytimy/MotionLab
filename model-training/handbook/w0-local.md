# W0 本机复验 · 2026-12-26

**原版 CPU 跟踪通过工程初筛。** 用发布的 354 路预训练档，在原版 Warp CPU 后端按原顺序一次评估全部 108 条留出动作。回报 0.89838248，比手册参考值 0.903 低 0.00462，失败 1 条。保留这次失败和原有阈值。未用留出动作选择模型、改参数或生成专项训练数据。

| 项目 | 复核结果 |
|---|---|
| [授权输入](w0-local/intake.json) | 972 训、108 测，共 605,686 帧，100 Hz，单一关节布局，缺失和跨集相同轨迹均为 0。两侧 21 个受试者目录全部重叠，仅说明未见片段 |
| [版本和权重](w0-local/assets.json) | 上游 d629c12，子模块 2d68695，KIT 数据修订 c3327a8，权重修订 d3fdd54。清单、数据树和权重指纹一致 |
| [上游原版测试](w0-local/tests.json) | 96 通过。目标 MyoFullBody 的十项环境测试全通过，含模拟与解析一致性和四轮微型训练存取。另跳过 9 项 CUDA、20 项缺可选 MS-Human-700 样本的测试 |
| 训练集开发检查 | 五条旧开发动作回报 0.90248，失败 0。独立于留出评估 |
| [108 条回放](w0-local/eval-cpu.json) | 60,982 个参考帧，60,364 个有效步，逐条核对起点、长度、提前终止、重置掩码、89 维姿态及 354 路激活。无动作噪声。冷暖缓存混合的单次耗时约 786 秒，不推算 GPU 速度 |
| GPU 前检查 | 在原版命令行解析到 1024 环境、2 ms × 5、随机初始化、500 轮仅世界模型、总计 600 轮、每 50 轮记录、每 300 轮存档。只解析配置，未启动这次短跑 |

## 复跑

按[第一章](01-reproduce.md)第 1.1 节在独立的上游检出目录准备输入。使用原版 uv.lock，macOS arm64、Python 3.12.11、Torch 2.14.1、mjlab 1.6.0、MuJoCo 与 MuJoCo Warp 3.11.0、Warp 1.18.0、musclemimic-models 1.0.6。CPU 135 的独立环境仍用其原有依赖。下面命令在上游工作目录运行，沿用第一章的 CHECK、RUN、REL 和管道失败即停设置。日志含片段名，回放与权重一起保存在私有目录。

```bash
uv run --frozen python "$(dirname "$CHECK")/w0_intake.py" > "$RUN/intake.json"
uv run --frozen ms-eval --task Mjlab-SuperMimic-Flat-MyoFullBody --device cpu \
  --checkpoint "weights/$REL" --motion-file data/musclemimic/kit_kinesis_test.txt \
  --action-noise 0 --record "$RUN/kit-cpu.npz" 2>&1 | tee "$RUN/eval-cpu.log"
uv run --frozen python "$CHECK" eval "$RUN/eval-cpu.log" "$RUN/kit-cpu.npz"
```

数据树指纹按相对路径排序。每个文件将 UTF-8 路径、零字节、发布文件的 SHA-256 小写十六进制、换行依次送入 SHA-256。基准来自固定修订与清单对应的 LFS 对象。公开库只保留整体摘要和汇总。

**剩余 W0** 在独立 GPU 运行目录按第一章重新检查 CUDA、Warp、原版测试、留出评估。通过后且租期足够时做 600 轮短跑及部署策略复载。已把日志根目录限定在本轮 RUN，并增加重载回放检查。未开通付费资源。完整训练状态恢复另验。此结果不签收候选 428 路人体或正式力量举训练。
