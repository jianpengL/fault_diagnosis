# 项目记忆 - 故障诊断因果鲁棒性认证

## 项目概况
- 硕士论文原型项目：面向证据溯源的运维故障诊断因果鲁棒性认证方法
- 3 创新点围绕 k_min 形成「检测→认证→优化」闭环
  - I1: VRC 因果鲁棒性认证（核心理论）
  - I2: GNN 证据关系质量评估（核心方法）
  - I3: k_min 作 RL 奖励的证据收集策略优化（应用拓展）
- 端到端流水线：故障描述 → ReAct Agent → 证据图 → GNN 降权 → VRC 认证 → 报告

## 代码结构
- 35 个 Python 源文件，8 个模块（agent/tool_filter/evidence_graph/scoring/gnn/vrc/rl/frontend）
- 9 组实验 E1-E9b + 6 个基线 B1-B6（+B6_norm），统一入口 experiments/run_all.py
- config/settings.py + config/thresholds.py 集中配置；prompt 模板版本化（config/prompts/*.yaml）
- demo.py 可直接运行（默认模拟器口径；--llm 走真实 LLM）

## 当前状态（2026-12）
- T1–T15 全部完成；E1–E9b 全部真实数据版，`outputs/results/run_all_summary.json` 全 ok
- 关键结论：GNN F1=0.945；E1 幻觉抑制率 0.930/CPR 0.930（McNemar p<0.001）；
  E9b 跨域迁移 F1=1.0；T7b 真实 LLM 一致率 87.0%（κ=0.673）
- GNN 训练数据 44983 边（L1 53样本/203边 + L2 44780边，L3 跳过）
- LLM 集成：vLLM + Qwen3-4B-AWQ（AutoDL 4090，OpenAI 兼容端点）；
  `llm.enabled` 默认 False（E1–E9b 复现口径保护）
- 嵌入：all-MiniLM-L6-v2 → PCA 64（离线时退化 hash 嵌入）
- RL：GRPO 已修（old_log_prob 保存 + ratio 更新），1600 样本×8×8=102400 轨迹，
  reward 1.8114→2.0437；但 k_min 与固定轮转持平（1.788 vs 1.788，机制已定位）
- 剩余工作：全部为论文撰写类（各章、文献综述、格式套排）

## 已知代码问题（待办）
- GNN fallback（_SimpleGATLayer）与 PyG GATConv 不完全等价
- B6 的 root_cause 传递存在冗余判断，应清理
- SufficiencyScore 边界：σ(0)=0.5=τ 处判定模糊（已用 tau=0.6 标定缓解）
- config/settings.py 的 embedding_model 字段与 embedding.py 硬编码 all-MiniLM-L6-v2 不一致

## 任务路线（TASKS.md T1-T15，全部完成）
1. T1-T3: 数据准备（BGL/HDFS 真实样本池 + 粗/精标注 + GNN 数据构造）
2. T4-T5: GNN 训练（F1=0.945）+ 参数优化（ρ 0.778→0.882）
3. T6-T8: VRC 标定（tau=0.6/conf=0.9）+ LLM 集成（vLLM）+ 端到端
4. T9-T11: 基线 + E1-E9 实验
5. T12-T13: RL 策略训练（GRPO）
6. T14-T15: Streamlit 前端 + 图表
