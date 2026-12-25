# CPU 100 · D0 归档与回归复核

## 版本

[冻结的 Zenodo 18399031](https://zenodo.org/records/18399031) 署名 Capital University of Physical Education and Sports，发布页列 CC BY 4.0。读取前保留来源、作者、版本、许可和处理说明，另审查涉及个人的数据使用范围。[后续记录 19720803](https://zenodo.org/records/19720803) 的参与者包 MD5 相同，光学包名称从 02_marker_based_data.zip 变为 02_markerbased_data.zip，MD5 也变化。仅凭摘要无法判断试次内容是否变化。禁止在冻结实验中混用。

[公开值清单](cpu-v100/records.json)来自发布页。当前执行环境直接下载旧版元数据返回 HTTP 403，没有完成两个实际归档的本地核验。校验工具先对照发布页 MD5、计算 SHA-256，再核验 ZIP 目录、CRC 和 C3D 数量。只在本地读取，不解压、不加载动作坐标。合成测试覆盖重复名称、路径歧义、版本混放和传输不匹配。通过后仍需人工核实人员身份隔离、动作语义与标记质量，不能自动放行训练。

```bash
python scripts/d0_archive.py
python scripts/d0_archive.py "$PRIVATE_ZENODO_18399031"
```

## 整套回归

在 model-training 目录运行。配置手册各章锁定供体、探针、校准数据、W0 检查点和五个 KIT 开发文件。PYTHONPATH 包含固定上游实现。各模块独立进程，避免 OpenSim、原生回调和其他运行时交叉影响。日志放在私有临时目录。失败、跳过、缺模块或复用旧日志均不能作为完整收据。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="scripts:tests:$PYTHONPATH"
export LOGDIR="$(mktemp -d)"
find tests -maxdepth 1 -name 'test*.py' -print0 | xargs -0 -P 3 -n 1 bash -c '
  name=$(basename "$1" .py)
  python -m unittest "$name" -v >"$LOGDIR/$name" 2>&1
' _
python scripts/regression_receipt.py "$LOGDIR"
```

[84 模块 290 项](cpu-v100/regression.csv)全部通过，无跳过。83 个模块在新目录重跑，新增归档测试单独运行后一起校验。该收据说明测试覆盖的行为与预期一致，其中包括按预期拒绝失败案例。不能由此推出完整人体已通过，也不代表独立团队复核或 GPU 结果。
