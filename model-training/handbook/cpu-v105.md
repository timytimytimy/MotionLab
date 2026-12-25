# CPU 105–111 · 杠铃能否由手和肩带共同承重

**固定双手中心间距 780 mm 时，八组局部姿势七组通过几何筛选，没有一组在两档有限摩擦下平衡 20 kg。** 这是规定姿势和力路下的静力诊断。没有推导真人力量上限，也没有要求 RL 前必须学会持杠。

![质量可行区间上端](cpu-v109/bar.svg)

## 角域勘误与重建

CPU 55 的 source_ranges 在肩旋转上用了宿主范围。改为 MoBL 与两套宿主取交。原八组中三组有肩旋转越界，超出 0.090–84.858°，另有腕偏角末位舍入差。[两套初值对照](cpu-v105/recheck.csv)各找回七组，重算两端点误差与肩胛凸包间隙绝对值均小于 0.001 mm，其余被检上肢凸包间隙至少 4.813 mm。[90° 输入和 T2 的两次补试](cpu-v106/restart.csv)最好一对仍差 30.39 和 30.26 mm。[保留失败行](cpu-v106/poses.csv)，不将局部失败当成不可达证明。角度是肩带输入，截面是探针位置，均不代表临床抬臂角或高低杠分类。

## 从几何解到受力解

1. 在静态纤维初始化下对 416 路及含提肩胛肌的 22 路取两端力值，使用 RadiusRoutes 路径。将各路之间的力视作独立区间。这放宽了激活动力学。检查左右胸锁、肩锁、肩、肘、前臂和腕共 24 个坐标。固定手指姿势，双手各允许任意力和力偶，未验手指抓力。未提供关节止挡反力、胸廓支撑及额外肩胛肋骨约束。
2. 令 f 为杠施加给人的载荷，Gf 等于杠重及对中心零合矩，C 由接触点雅可比转置构成。求肌力和 Cf 与所需静力矩之差的二范数。[消去杠的六维平衡约束](cpu-v107/balance.csv)后，仅双手时 20 kg 残差为 25.84–87.34 N·m。加两个不限方向的肩胛点力可以闭合，但这允许拉力。0 kg 仍有刚杆传递内力，与无杠不同。
3. [Clarabel 圆锥](cpu-v108/cone.csv)限制法向只能推。无限切向的解仍可利用数百牛切力，并非最小必要切力。μ 为 0.5 或 1 时，20 kg 最小残差分别为 4.062 和 0.680 N·m。二者是敏感性探针，没有据此修改引擎。独立用 [HiGHS 内外多边形](cpu-v109/capacity.csv)以 16、64、256 边求非负质量上下端，检查原始残差、对偶目标和包含关系。0°、30° 两截面连外包都无解。其余三组从 0 开始，256 边内外上端差不足 0.001 kg。两个求解器共享力学输入。
4. [逐列差分复验](cpu-v110/virtual.csv)对七组做两档扰动，逐个转动 24 轴，追踪 18 个力及力偶分量的材料点速度和转动。步长 1e−6 rad 时最大绝对差低于 3.3e−7。近腕偏角端点的中心差分只验证函数导数，不证明向外可动。
5. [112 个网格距离](cpu-v110/surface.csv)按手部两中心均值重建轴线，投影全部三角形边，另以 FCL 圆柱核对。FCL 返回负值记作相交标记，不当作穿透深度。三组肩胛凸包接触时，实际三角面仍差 0.013–0.142 mm。躯干骨面至少相隔 36.787 mm，不能凭空加背部反力。若仅由杠中心垂直分担重量且不引入力偶，[反事实下界](cpu-v110/bypass.csv)在 90° T4、μ=1 仍需约 16.77 N。其余无解行不可据此推算。未施加任何支撑。
6. [五种握距](cpu-v111/width.csv)重新求姿、序列化和独立回放。按 [610](cpu-v111/audit_610.csv)、[700](cpu-v111/audit_700.csv)、[780](cpu-v111/audit_780.csv)、[810](cpu-v111/audit_810.csv)、[900](cpu-v111/audit_900.csv) mm 顺序分别保留 0、0、7、5、0 对。每对两档摩擦均未平衡 20 kg。使用同一初值来源，未涵盖其他局部解。下一个实验须先标定接触表面和力传递到哪些骨段，再接 MuJoCo 动态接触。禁止把静力解写入环境。

## 复现

从 model-training 目录运行，按前序文档准备 donor、DN_PROBE 及 CPU 55 的两份表。仅提交脚本和汇总数值。

```bash
set -eu
mkdir -p out{105..111}
python scripts/upper_common.py "$TSM_DIR" handbook/cpu-v55/tangent.csv handbook/cpu-v55/continuation.csv out105
python scripts/upper_restart.py "$TSM_DIR" out105 out106
python scripts/bar_balance.py "$TSM_DIR" "$DN_PROBE" out106 out107
python scripts/bar_cone.py "$TSM_DIR" "$DN_PROBE" out106 out108
python scripts/bar_capacity.py "$TSM_DIR" "$DN_PROBE" out106 out109
python scripts/bar_plot.py out109
for part in surface virtual bypass
do
  python "scripts/bar_$part.py" "$TSM_DIR" "$DN_PROBE" out106 out110
done
python scripts/bar_width.py "$TSM_DIR" "$DN_PROBE" handbook/cpu-v55/continuation.csv out111
```

## 独立检查已归档的表

从 main 回读八份表，使用 [独立脚本](../scripts/bar_review.mjs)重算两侧准入，逐侧检查推力符号和切力上限，对照 780 mm 的 7 组姿势 × 2 档有限摩擦 × 3 个质量。42 个圆锥残差判定与 256 边的质量区间一致，最大区间上端差为 0.000958 kg，握距扫描重跑的最大残差差为 3.01e−7 N·m 以内。只检查外包多边形随边数增加而收紧。内接多边形顶点随边数旋转，内包上限可局部下降。

[结果](bar-review.json)含六个反例，逐一故意破坏准入、残差、区间、求解检查、单向性和摩擦条件，全部被拒。V8 中执行了检查与反例函数。Node 文件入口已复验，输出与归档一致，在 model-training 下运行 `node scripts/bar_review.mjs`。此检查复核已归档数值，不检验底层人体几何和肌力是否真实。
