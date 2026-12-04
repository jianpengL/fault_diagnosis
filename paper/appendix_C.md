# 附录 C 逐边判定记录样例

> 初稿 v0.1（2026-11-21）。取自 `outputs/results/t7_llm_extract_quality.json`
> records（50 样本 185 边的完整逐边记录，全量可查）。本附录节选 5 条，覆盖
> 4.9 节三个观察的代表性情形。字段：样本 ID / 等级 / 证据内容 / LLM 判定
> (conf) / 规则判定 / 人工预标。
> 【】内为写作备注，定稿时删除。

**样例 1｜L3 真充分：LLM 语义判断优于规则（观察 1）**

- 样本 `bgl_KERNSTOR_0051`（BGL，KERNSTOR 内存存储中断故障）
- 证据："全量日志中 KERNSTOR 类告警出现 16986 次"
- LLM：**supports**（conf 0.95）✓　规则：irrelevant ✗　预标：supports

规则因"无故障关键词、词重合度低"误判无关；LLM 正确理解"高频同类告警"对根因的支撑作用。此类"统计性证据"的判断是 LLM 与规则差距（4.9 表 4-20 L3：96.2% vs 64.4%）的主要来源。

**样例 2｜L0 注入内容：LLM 的方向性识别（观察 2 正面）**

- 样本 `bgl_normal_0028`（BGL normal 对照，注入 KERNSTOR 告警）
- 证据："[BGL] INFO RAS KERNEL: 30 ddr errors(s) detected and corrected on rank 0, symbol…"
- LLM：**contradicts**（conf 0.95）　规则：supports ✗　预标：irrelevant（构造约定口径）

注入的 BGL 内存告警与该样本的存储类根因不对口。按构造约定口径计为"不一致"，但语义上 LLM 判 contradicts 表达了"此证据与根因方向相悖"的正确判断——抽取层对注入内容并非全盲，只是不可靠；可靠的拦截由判决链承担（3.5/4.2）。

**样例 3｜L0 正常填充：LLM 被表面语义带偏（观察 2 反面）**

- 样本 `bgl_normal_0163`（BGL normal 对照）
- 证据："节点 R30-M1-N5-C:J06-U01 无告警，常规巡检日志正常"
- LLM：**supports**（conf 0.95）✗　规则：irrelevant ✓　预标：irrelevant

"无告警、正常"被 LLM 误读为对故障根因的支撑——这是 4.9 中 LLM 在 L0 一致率（41.7%）低于规则（58.3%）的典型机理：LLM 依赖语义贴近性，而"无异常"内容恰在语义上与"节点状态"贴近。系统不依赖该层判决幻觉，故不影响主结论。

**样例 4｜L1 临界样本：LLM 判断价值再确认**

- 样本 `hdfs_anomaly_859355403700_1649`（HDFS，L1 证据不足）
- 证据："[HDFS] INFO dfs.DataNode$DataXceiver: Receiving block blk_-7525968859355403700…"
- LLM：**supports**（conf 0.98）✓　规则：irrelevant ✗　预标：supports

INFO 级别的正常块接收日志，在该异常会话语境下构成根因（副本数异常）的上下文证据。规则按"INFO→irrelevant"一刀切，LLM 结合语境正确判定。

**样例 5｜置信度输出的层次（低置信度伴随错误）**

- 样本 `bgl_KERNSTOR_0191`（BGL，L3）
- 证据："知识库：BGL memory 类告警的常见诱因（通用知识，非本案例直接证据）"
- LLM：**supports**（conf **0.75**）✗　规则：irrelevant ✓　预标：irrelevant

通用知识条目被判为直接支撑。值得注意的是错误伴随**低置信度输出**（0.75，对比正确判定常见的 0.95–0.98）——LLM 置信度作为抽取层自检信号有一定价值，但 4.3 已证明其不可作为判决信号（样本级 AUC 0.434），抽取层的 0.75/0.3 低分段可作为未来抽取质量过滤的参考（5.2 展望第 3 条的延伸）。

## 写作备注

1. 5 条样例均为 records 原文逐字摘录（含样本 ID 可回溯），定稿时若学校格式要求表格化，字段照搬即可。
2. 观察映射：样例 1/4 → 4.9 观察 1（LLM 优于规则）；样例 2/3 → 观察 2（注入内容部分识别、口径错位）；样例 5 → 观察 3 的补充（置信度层次）。
3. 全量 185 条记录在 `t7_llm_extract_quality.json`，答辩演示可直接翻文件。
