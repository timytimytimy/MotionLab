# CPU 84 · 整体验收证据预检

[最小覆盖索引与字段](cpu-v84/scope.json)由手册六模块、五变体、五阶段、左右、三个负重条件、五验证层展开，共 4500 个索引。这是覆盖检查的索引下限，不能当作实验数、进度分母或已测数量。结构与外部对照可用同一证据覆盖多个适用索引，但须逐行映射。左右表示同一任务的两侧传力，中央结构无需人为拆成两块肌肉。负重条件表示场景，例如释放阶段记录卸载，不表示离手后还有手部受力。

## 接入

- 先按[验收手册](body-acceptance.md)冻结范围。在私有目录准备 manifest.json，至少含 body_hash、scene、toolchain、solver、licenses、rebuild。人体哈希为小写 SHA-256。protocol.json 绑定 body_hash、manifest_sha256、initial_states、perturbations、calibration、holdout、light_kg 与 checks。两个数据清单用稳定人员标识，必须非空且不相交。轻杆不得使用封存的 15 kg。原 body-protocol.json 仅供空载站姿，不得复用为正式协议。
- checks 是必验行数组，按 scope.json 的六维名称，加 muscle、axis、metric 唯一定位。每项声明字符串 unit、limit、op，比较符支持 <=、>=、==。事先在独立审查记录固定 protocol.json 文件的 SHA-256。后验生成哈希不能证明预注册。
- coverage.csv 的列名和顺序见 fields。required 固定 1。每条已测记录绑定 trials/ 下非空文件、sha256 与有限数值。失败、代理、未测均需原因。拒绝缺项、重复、改阈值、非有限值、假通过和越目录证据。复验者另核对试验内容、原始曲线、许可、人体重建、留出身份、反例、CPU 与 Warp 一致性和 decision.md。预检不解析曲线，不鉴别伪造证据，不能授权训练。

```bash
python scripts/body_evidence.py --scope
python scripts/body_evidence.py "$PRIVATE_BUNDLE" "$PREREGISTERED_SHA256"
python -m unittest discover -s tests -p test_body_evidence.py -v
```

[累计回归](cpu-v84/regression.csv)含 4 项合成测试，覆盖整表、缺行、代理、篡改、非有限值及数据泄漏。合成整表也始终 training_authorized=false。实际人体尚无完整、独立核签的协议和证据包。
