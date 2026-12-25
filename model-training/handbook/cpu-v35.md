# CPU 35 · 72 路缺源肌肉的结构对照

继续保留 72 路独立源缺口。[逐路表](cpu-v35/sources.csv)由 CPU 16 缺源清单、CPU 8 宿主路径和 [MS-Human-700 固定版本](https://github.com/LNSGroup/MS-Human-700/tree/2d686957aefd5739cf4d2859a6acfd94c8f84400) 的两个不同模型片段生成。只比较路径点所属骨段序列，未比较局部附着坐标、绕行物、耦合、力速曲线或动作效果。按相同骨段顺序筛选也不能证明来源独立。

|组别|通道|骨段序列相同|下一项检查|
|---|---:|---:|---|
|LTpT|18|0|宿主以 torso 聚合，供体有多级胸椎。先在同一胸腰姿势比较附着坐标及力臂|
|QL_mid|10|0|分清第十二肋骨与整体躯干框架|
|MF|12|12|核对同名椎骨局部系、力臂和力学参数|
|IO1–3|6|0|供体腹部连骨盆，宿主连骶骨。与 [CPU 30](cpu-v30.md) 骨盆装配联查|
|手内肌|26|4|仅 RI3、RI4 及左侧同名假设匹配。右手供体不能作为独立左手证据|

## 判读

- 躯干按固定文件中句点替换为下划线的名称核对。顶层站点的骨段由主文件 include 所在父体确定。骶骨和骨盆即使焊接，也要检查局部位姿变化后的世界坐标。
- 手部按候选功能映射，骨段名仅去侧别后缀。RI2 的两个候选头分别从第一、第二掌骨起始，表中记录参数和，不能据此共用同一条肌路。UI_UB5 与 ADM 也不应因同一力尺度而合并。
- 四条 LU_RB 和四条 UI_UB 的右手宿主路径终点在中节指骨，供体候选在近节指骨。两者对近端指间关节的直接力臂不同，不能直接替换。还要分开核对伸肌腱膜传力及主动张手。
- [MyoHand 上游说明](https://github.com/MyoHub/myo_sim/blob/main/myo_sim/models/arm/README_hand.md)明确存在转换后惯量、关节动力学和接触修改。[MyoSuite 原文 §3.1](https://arxiv.org/abs/2205.13600)说明部分内在肌用了功能研究。[Lee 等](https://doi.org/10.1371/journal.pone.0121712)与 [ARMS](https://faculty.eng.ufl.edu/nichols/resources/) 分别用于追溯路径与任务测试。当前代理 XML 的 gainprm 第三项仅报告模型设置。它不能替代原始 OpenSim、实测力或实际运行的 DN 肌纤维参数。

## 复现及限制

本轮直接在 V8 执行脚本的 audit 函数，读取固定提交的原文件。删除源条目、改变 include 父体、缺失站点、删除驱动四种反例均拒绝。执行器离线前的 MuJoCo 手部探索与整套测试未全部回收，不计入本轮签收。Node 文件读取入口待执行器恢复后单独复验。

```bash
# 在 model-training 下执行，MS 指向上述提交
node scripts/source72.mjs "$MS" > /tmp/owners72.csv
diff -u handbook/cpu-v35/sources.csv /tmp/owners72.csv
```

脚本只适用于已知格式的固定文件。对未锁版或其他 XML 不提供通用解析保证。第三方模型文件不入仓。
