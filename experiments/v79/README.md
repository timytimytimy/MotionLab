# 复现 V79

从 V79 仓库根目录运行。需要 Node 24、Python OpenSim 4.6、MuJoCo 4.2.0、NumPy、SciPy、ezc3d。按源码校验模型哈希。数据文件放在仓库外。

- [RLU](https://raw.githubusercontent.com/opensim-org/opensim-models/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/RajagopalLaiUhlrich2023.osim) 路径设为 RLU。
- [TL](https://raw.githubusercontent.com/ps605/OpenSim_SpineMoco/main/OpenSim/In/Models/Fullbody_TLModels_v2.0_OS4x/MaleFullBodyModel_v2.0_OS4.osim) 路径设为 TL。
- 从 [GroundLink](https://csr.bu.edu/groundlink/) 的 s001 和 s002 各取 squat_2、squat_3、squat_4 三个 C3D，分别将两个目录设为 S1 和 S2。以上均使用绝对路径。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1
v=experiments/v79
out=$(mktemp -d)
echo "$out"
npm ci
git worktree add --detach "$out/v78" 86935cee28186b7b310c63e32397e5b890bb884f
mkdir -p "$out/v78/$v"
cp "$v/record.mjs" "$v/capture.sh" "$out/v78/$v/"
(cd "$out/v78" && npm ci && bash "$v/capture.sh" "$out/old")
python "$v/classify.py" "$out/old/all" > "$out/classes78"
python "$v/native_hip.py" "$RLU" "$out/old/all" > "$out/hips"
python "$v/shoulder.py" "$out/old/all"
python "$v/wrench.py" "$out/old/all" > "$out/moments"
python "$v/ablate.py" "$out/old/all" "$out/moments"
python "$v/wall.py" "$TL" "$out/wall.json"
cmp "$out/wall.json" src/biomechanics/human/wall.json
python "$v/predict.py" "$out/old/all" "$out/moments" "$out/wall.json" "$out/old/ids"
python experiments/m4/ground_check.py "$S1" "$S2"
bash "$v/capture.sh" "$out/new"
python "$v/classify.py" "$out/new/all" > "$out/classes79"
python "$v/wrench.py" "$out/new/all" > "$out/new-moments"
python "$v/compare.py" "$out/old/all" "$out/new/all" "$out/moments"
python "$v/certificate.py" "$out/new/all"
python "$v/hip_report.py" "$out/hips" "$out/new/all"
python "$v/path_delta.py" "$out/old" "$out/new" > "$out/delta.jsonl"
node experiments/m4/forward.mjs "$out/new"
python "$v/preload.py" "$out/new"
python experiments/m4/forward.py "$out/new"
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
node experiments/m4/worker.mjs "$out/new"
npm run test:worker:mujoco
```

delta.jsonl 各列为动作、体型、预设、从零开始的帧号、两版最大残差、两版最大残差轴、共有路径张力绝对改变量总和、当帧分类。原始数据、模型文件、临时输出不上传。分类与反例见 [报告](../../docs/V79.md)。Worker 一致性检验故意在传统硬拉第 31 帧给悬空杠片施加支撑，以验证两个执行端均拒绝错误输入。
