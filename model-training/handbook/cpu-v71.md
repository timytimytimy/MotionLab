# CPU 71 · 右侧肩胛骨运动学外部核对

![20 名受试者对照](cpu-v71/external.svg)

采用 [SPARTACUS 固定提交](https://github.com/Spartacus-shoulder-kinematics-dataset/shoulder-kinematics/tree/ec0677cf0b8b7522dd64e44f6e20a0127e412544) 的 [关节元数据](https://github.com/Spartacus-shoulder-kinematics-dataset/shoulder-kinematics/blob/ec0677cf0b8b7522dd64e44f6e20a0127e412544/spartacus/dataset/dataset_clean_of_joint_data.csv) 与 [Henninger 等的双平面透视资料说明](https://zenodo.org/records/7542069)。本次实际读取 SPARTACUS 6a_PA 的 20 人右侧额状面抬举共 60 份角度曲线。未获得原始透视片或逐人胸廓网格，未发布个体数据。只用于外部开发核对，未训练模型。与后续独立测试集按来源和人隔离。

## 对齐方法

- 三个分量逐样本核对抬举角一致。按元数据内旋序列 YXZ、单位度转换为旋转矩阵，30–120° 每 15° 取第一次上穿的球面插值，不外推。同时比较按角度排序的插值。
- 模型使用原联动肩带。先比较直接输入关节角，再用肩中心至肘轴心方向相对胸廓纵轴和额状面求解两角。后者仍是标志代理，并不等价于测量研究的完整解剖标志。[输入与输出](cpu-v71/pose.csv)分开保存。
- 比较两姿态间相对旋转的最小角度，随后把相邻区间的旋转向量都表达在胸廓系，比较两向量夹角。两个指标均对前后固定的坐标旋转不变。它们不能检查绝对位姿、平移或某一解剖分量的正负号。

## 发现

[11 个区间](cpu-v71/comparison.csv)的模型转角均在样本 P10–P90 中。30° 到 120° 模型 38.28°，实测中位 32.80°。这些区间高度重叠，不能理解成 11 个独立样本。

[旋转轴变化](cpu-v71/turns.csv)在 90° 附近偏小。相邻 15° 区间模型 2.95°，样本 P10 为 4.31°。改用 30° 区间模型 5.91°，P10 为 7.39°。小角度轴向估计对噪声敏感。该范围仅描述本组样本，未预设为正式验收阈值。坐位抬臂不能替代卧推、背杠及独立肩带前向验证。不得直接把实测中位曲线写入约束。

## 复现

使用上述固定提交的本地副本 SPARTACUS。文件名和换行标准化后的内容均纳入校验。[73 模块 258 项](cpu-v71/regression.csv)含坐标系不变性、已知转轴、非单调采样测试。

```bash
set -e
mkdir -p out71
python scripts/scapula_external.py "$TSM_DIR" "$SPARTACUS/spartacus/data/#6_Henninger_et_al/6a_PA" out71
python scripts/external_plot.py out71 >out71/external.svg
PYTHONPATH=scripts:tests python -m unittest test_scapula_external -v
```
