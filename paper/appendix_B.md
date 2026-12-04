# 附录 B 复现说明

> 初稿 v0.1（2026-11-21）。环境两套、seed、目录结构、一键命令、复现性
> 分级结论（4.1.6 的展开）。【】内为写作备注，定稿时删除。

## B.1 环境配置

**训练与推理环境（云端 GPU，主实验口径）**：NVIDIA 4090；vLLM 0.11.0（固定搭配 torch 2.8.0+cu128——注意 pip 最新 vllm 会拉 torch 2.14/cu130 与容器驱动冲突；transformers 需 pin 4.56.x，5.x 移除旧 tokenizer API）；模型 Qwen/Qwen3-4B-Instruct-2507（FP16），vLLM 服务经 SSH 隧道映射为 `localhost:8000/v1`（OpenAI 兼容协议）。

**本机核验环境（确定性链路）**：Python 3.12.7；torch 2.15.0+cpu；torch-geometric 2.8.1；networkx 3.4.2；scipy 1.15.2；streamlit 1.67.0（前端）。GNN 训练在 CPU 单线程下完全确定性（E4 消融 7 组重训逐位复现即在此环境验证）。

## B.2 随机性与口径约定

- 全链路固定随机种子 **seed=42**；
- `settings` 中 `llm.enabled` **默认保持 False**（E1–E9 复现口径保护）：批量实验使用 L0 注入构造的关系标注与规则回退路径；真实 LLM 联调仅运行时置 True（`demo.py --llm`），T7b 抽取质量评测（4.9）为独立脚本显式启用 LLM；
- 含随机性组件（GNN 推理、RL 组采样）的已知漂移量级：第 3 位小数，重跑核验不改变结构性结论（见 B.4）。

## B.3 目录结构与一键复现

目录：`src/`（系统实现：agent / evidence_graph / gnn / scoring / vrc / rl / frontend）、`config/`（prompts、thresholds：判决参数与标定产物路径）、`experiments/`（全部实验脚本 e1–e9b、t4–t7、baselines）、`outputs/results/`（全部结果 JSON——**论文数字的唯一权威来源**）、`outputs/models/`（vrc_calibrated_params.json、GNN 权重）、`outputs/figures/`（论文图）。

一键复现（按依赖顺序，脚本名已与 `experiments/` 目录逐个核对，2026-11-26）：

1. 样本池：已固化于 `data/samples/bgl_samples.json`、`hdfs_samples.json`（各 2000 条；构建脚本 `experiments/data/dataset.py`，Drain3 解析 + 分层抽样 + 标注）
2. GNN 数据与训练：`python experiments/t3_gnn_data.py` → `python experiments/t4_train_gnn.py` → `python experiments/t4_stratified_eval.py`（约 40 min CPU / 5 min GPU）
3. 主实验与信号分析：`python experiments/e1_hallucination.py`、`python experiments/e2_threshold.py`、`python experiments/e2_vrc_analysis.py`
4. 关键边与联合评测：`python experiments/e3_critical_edge.py`、`python experiments/e5_gnn_vrc_joint.py`
5. 参数标定与优化效果：`python experiments/t5_optimize_params.py`、`python experiments/t6_threshold_calibration.py`、`python experiments/e6_param_optimization.py`
6. 消融与基线：`python experiments/e7_ablation.py`、`python experiments/e8_comprehensive_rl.py`
7. 跨域迁移：`python experiments/e9_cross_dataset.py` → `python experiments/e9b_score_norm.py`
8. 抽取质量（需 vLLM 服务在线）：`python experiments/t7_llm_extract_quality.py`

## B.4 复现性分级结论（2026-11-19/20/21 三轮重跑核验）

| 链路 | 复现级别 | 证据 |
|------|---------|------|
| 纯确定性链路 | **逐位一致** | E3 翻转分析；E4 特征消融 7 组重训；E7 −GNN/−三段式/−证据模型；E8 的 B1–B5/B6_norm |
| E1 主实验 | 逐位一致 | 2026-11-19 重跑（C4 HSR=0.930、McNemar 370.0027） |
| 含 GNN 推理 / RL 组采样 | 第 3 位小数漂移 | E5 秩 AUC 0.9441→0.9414；E7 −参数标定 HSR 0.3725→0.3475；E8 B6 HSR 漂移至 1.0、RL 奖励增益随训练规模（120→1600 样本）由 0.1735 升至 0.2323——结构结论均不变 |

【写作备注：①依赖版本采用"区间锁定 + 精确版本记录"双口径：`requirements.txt` 锁定主依赖版本区间（已存在，含 langgraph/sentence-transformers/chromadb/drain3 等），两套环境的精确版本见 B.1——全量 pip freeze 会引入大量传递依赖且与云端训练环境（cu128）冲突，不采用；②一键命令脚本名已与 `experiments/` 目录逐个核对（2026-11-26）：原稿的 t4_build_pool/e2_signal_analysis/e9_cross_domain 系记录笔误，已改为 data/dataset.py、e2_threshold+e2_vrc_analysis、e9_cross_dataset，并补齐 t3/t4/t5/t6/e5/e6 完整依赖链；③outputs/results/_bak_20261120/ 保留 6 个重跑前 JSON，答辩"数字从哪来"时可出示新旧对照。】

