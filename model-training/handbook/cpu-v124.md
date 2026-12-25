# CPU 124 · 静态图谱能否补上杠铃与上背接触

结论是目前不能。固定 [CPU 106 的手位](cpu-v106/poses.csv)和 29 mm 杆，以两种配准独立估计初触。7 组中 5 组连是否接触都发生变化。不得从中挑一个能承重的缩放系数，也不向模型施加图谱支撑。

![静态皮肤初触位置敏感性](cpu-v124/contact.svg)

图中左侧表示仍有空隙，右侧表示杆中心已越过静态曲面的初触位置。横轴是杆从后向前的位移，单位 mm。角度沿用原台架坐标。这里没有模拟组织变形，正数不能解释为压入深度。两条柱均来自可复算的静态几何。

## 配准与独立检查

从 [BodyParts3D 4.0](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/README_e.html) 的 isa_BP3D_4.0_obj_99.zip 读取三角面。来源标注为 BodyParts3D, © The Database Center for Life Science licensed under [CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)。将顶点变为 (−Y,Z,−X)，只发布几何计算统计。脚本固定文件 SHA-256。FJ 编号依照同版 isa_element_parts.txt，SHA-256 为 a3de74423f943b0d724ae8f59b3a817f87c423a544f8db98113b1980817cbeaf。

以奇数胸椎整骨包围盒中心拟合矢状面旋转和平移，第二组另估统一尺度，禁止镜像。偶数胸椎不参与拟合。上六对肋骨到宿主肋骨网格最近顶点的距离另算，不当作面间距。整骨中心也不能充当关节中心。

| [配准](cpu-v124/registration.csv) | 比例 | 拟合均差 mm | 留出均差 mm | 肋骨顶点 P95 mm | 杆越过皮肤初触 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 刚体 | 1 | 11.44 | 11.55 | 15.34 | 7/7 |
| 相似 | 0.8783 | 4.10 | 5.00 | 27.63 | 2/7 |

[70 条结果](cpu-v124/envelope.csv)含皮肤、斜方肌、三角肌、部分肩袖和肩胛骨。将横杆投影到矢状面，逐边求 x − √(r² − (y − H)²) 的最小值，水平边取最靠后端。侧向位置仅标示最先接触的点。图谱肩胛仍在原姿态，无法再现宿主已摆位的肩胛。胸椎拟合改善同时肋骨误差恶化，不能据此预测压强、承重或动作中滑移。

## 后续验收边界

需要同一姿态下相互对应的骨标志、背部外形和有载接触观测。先用骨标志配准，在未参与拟合的姿态测初触位置与法向，再用独立载荷检验合力、力矩、滑移和撤杠。若无法区分初触与间隙，继续报告不确定，不用弹簧或摩擦填补。保留 [CPU 105–111](cpu-v105.md) 的骨接触反例。

在 model-training 目录运行。

```bash
python scripts/back_atlas.py "$ATLAS_ZIP" "$TSM_DIR" "$DN_PROBE" handbook/cpu-v106 "$OUT"
python scripts/back_plot.py "$OUT/envelope.csv" > "$OUT/contact.svg"
```
