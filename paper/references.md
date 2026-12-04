# 参考文献清单（检索核实版，2026-11-21）

> 供 1.2 综述成文与第 2 章引用填充。分四组：①传统日志分析（1.2.1）、
> ②LLM 运维与 RCA（1.2.2）、③幻觉缓解（1.2.3）、④技术锚点（第 2 章）。
> ✅ = 出处已联网核实；⚠️ = 凭通识给出、定稿前在知网/DBLP 复核。
> 【Rn】为临时编号，学校模板（GB/T 7714 顺序编码制）确定后全局替换。

## 第 1 组 传统日志分析与根因分析（1.2.1）

- 【R1】✅ He S, Zhu J, Zheng Z, Lyu MR. Drain: An online log parsing approach with fixed depth tree. IEEE ICWS 2017: 33-40.（Drain 原论文——2017 不是 2020；Drain3 为其工业增强版）
- 【R2】✅ Zhu J, He S, Liu J, He P, Xie Q, Zheng Z, Lyu MR. Tools and benchmarks for automated log parsing. ICSE 2019 (SEIP).（Logparser 基准 + Drain3 载体）
- 【R3】✅ Zhu J, He S, He P, Liu J, Lyu MR. LogHub: A large collection of system log datasets for AI-driven log analytics. arXiv:2008.06448, 2020（TDSC 期刊版定稿前复核）.（BGL/HDFS 数据集出处）
- 【R4】✅ Oliner A, Stearley J. What supercomputers say: A study of five system logs. IEEE/IFIP DSN 2007: 575-584. DOI 10.1109/DSN.2007.103.（BGL 数据的原始研究）
- 【R5】⚠️ Xu W, Huang L, Fox A, Patterson D, Jordan M. Detecting large-scale system problems by mining console logs. ACM SOSP 2009.（HDFS 日志挖掘经典）
- 【R6】✅ He S, Zhu J, He P, Lyu MR. Experience report: System log analysis for anomaly detection. IEEE ISSRE 2016.（模板级异常检测经验报告）
- 【R7】⚠️ 调用图/因果图 RCA 1-2 篇：候选 PC 因果发现类、PC-PageRank（RCAEval 基准脉络）【按 DBLP 选定】
## 第 2 组 LLM 运维与根因分析（1.2.2）

- 【R8】✅ Ahmed T, et al. (Microsoft). Automatic root cause analysis via large language models for cloud incidents (RCACopilot). arXiv 2023；ACM 出版版 DOI 10.1145/3627703.3629553.（LLM RCA 代表作：44,340 起 Microsoft 事故）
- 【R9】✅ A Survey of AIOps in the Era of Large Language Models. arXiv:2507.12472, 2025.（LLM4AIOps 综述，183 篇论文，指出"全自动修复证据有限"——与本文拒答立场呼应）
- 【R10】✅ LLM4Log: A systematic review of LLM-based log analysis. 2025.（145 篇 2020-2025 系统综述，覆盖日志解析到 RCA 全链路）
- 【R11】✅ D-Bot: 数据库故障诊断 LLM agent. VLDB 2024.（LLM agent + 诊断工具的同类工作）
- 【R12】⚠️ AIOpsLab (MLSys 2025) / ITBench (ICML 2025)：运维 agent 评测基准【核实选定其一】
- 【R13】⚠️ 中文：刘轩昊等. 大语言模型协同的网络运维综述. 计算机应用（joca.cn 27786）.（中文文献 1）
- 【R14】⚠️ 中文：智能运维的实践: 现状与标准化. 软件学报（jos.org.cn 6876）.（中文文献 2）
- 【R15】⚠️ FLASH / NetAssistant (NSDI 2024) 等按需 1-2 篇
## 第 3 组 LLM 幻觉缓解（1.2.3）

- 【R16】✅ Ji Z, et al. Survey of hallucination in natural language generation. ACM Computing Surveys（arXiv:2202.03629）.（幻觉分类学：intrinsic/extrinsic——本文"证据幻觉 vs 文本幻觉"区分的依据）
- 【R17】✅ Lewis P, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS 2020.（RAG——rag_search 工具的方法学出处）
- 【R18】⚠️ Wang X, et al. Self-consistency improves chain of thought reasoning. ICLR 2023.（自一致性——VRC 多轮核查的思想近源）
- 【R19】⚠️ Madaan A, et al. Self-Refine: Iterative refinement with self-feedback. NeurIPS 2023.（自我反思——B2 反思基线的方法学出处）
- 【R20】⚠️ verbalized confidence / LLM 校准研究 1-2 篇（如 Xiong et al., Can LLMs express their uncertainty? ICLR 2024）——支撑"LLM 自评置信度不可靠"的文献基础【核实】
- 【R21】⚠️ 中文：大语言模型的幻觉问题研究综述（清华/对外经贸，2024）.（中文文献 3）

## 第 4 组 技术锚点（第 2 章引用）

- 【R22】⚠️ Veličković P, et al. Graph attention networks. ICLR 2018.（GAT——3.4/2.3）
- 【R23】⚠️ Fey M, Lenssen JE. Fast graph representation learning with PyTorch Geometric. arXiv:1903.02428, 2019.（PyG——2.3）
- 【R24】⚠️ Lin T-Y, et al. Focal loss for dense object detection. ICCV 2017.（Focal Loss——3.4）
- 【R25】⚠️ Shao Z, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). arXiv:2402.03300, 2024.（GRPO——2.4/3.2）
- 【R26】⚠️ Yao S, et al. ReAct: Synergizing reasoning and acting in language models. ICLR 2023.（ReAct——2.2/3.2）
- 【R27】⚠️ Kwon W, et al. Efficient memory management for large language model serving with PagedAttention (vLLM). SOSP 2023.（vLLM——2.2/4.10）
- 【R28】⚠️ Qwen3 技术报告（arXiv 2505.09388, 2025）或 Qwen2.5 报告按实际模型选定.（2.2）
- 【R29】⚠️ McNemar Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 1947.（2.5）
- 【R30】⚠️ Cohen J. A coefficient of agreement for nominal scales. Educational and Psychological Measurement, 1960.（κ——2.5/4.1）
- 【R31】⚠️ Mann HB, Whitney DR. On a test of whether one of two random variables is stochastically larger than the other. Annals of Mathematical Statistics, 1947.（秩 AUC——2.5）
- 【R32】⚠️ MiniLM：Wang W, et al. MiniLM: Deep self-attention distillation. 2020（或 sentence-transformers 文献）.（2.1/3.4 嵌入）

## 使用说明

1. 编号 R1-R32 为工作编号，定稿时按学校模板（GB/T 7714）顺序编码制统一重排并全局替换【Rn】标记；
2. ⚠️ 条目（约 14 篇）为通识出处，知网/DBLP 复核页码年份后转 ✅；全部核实工作量约 1 小时；
3. 中英文配比：中文文献 3 篇（R13/R14/R21），符合硕士论文一般要求，如学校要求更多可加 1-2 篇（候选：软件学报 AIOps 类近年论文）；
4. 与正文占位的对应：sec1_introduction.md 1.2 节的【按检索补充】标记即本清单填充位置；sec2_background.md 写作备注 1 列出的 12 个锚点 = R22-R32 + ReAct。
- 【R33】LangGraph: building stateful, multi-actor applications with LLMs[EB/OL]. https://github.com/langchain-ai/langgraph.（Agent 状态编排框架，正文 3.2 引用；预编号版为 [31]，MiniLM 顺延 [32]）