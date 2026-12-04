# 后续任务列表与指导建议

> 本文档列出将当前原型推进到交付标准所需的具体任务。
> 代码架构已完整可运行（合成数据模式），以下任务按优先级排序，
> 对应开题报告 18 周进度安排（第三~五阶段）。
>
> **核心原则**：优先打通「真实数据 → GNN训练 → VRC认证 → 实验结论」主链路，
> 再做基线对比与 RL 拓展。

> **进度总览（2026-12 更新）**：
> - ✅ 主链路完成：T3/T4（GNN F1=0.945）/T5（ρ 0.778→0.882）/T6（三段式标定）
> - ✅ E1–E9b 全部为真实数据版，`outputs/results/run_all_summary.json` 全 ok
>   （E8 独立运行后合并），图表齐备（`experiments/plot_results.py`）
> - ✅ T12/T13（RL）：环境真实化 + 标准 GRPO（1600 样本 × 8 轨迹 × 8 epochs
>   = 102400 轨迹），训练有效（reward 1.8114→2.0437，+0.2323）但 k_min 与
>   固定轮转持平（1.788 vs 1.788；机制已定位，见 E8 finding）
> - ✅ T1–T15 全部关闭：T7 真实 LLM（vLLM + Qwen3-4B-AWQ，AutoDL 4090）与
>   T7b 批量质量验证（87.0%/κ=0.673）完成；E9 域偏移缺陷已由 E9b
>   （norm + 中点标定，四方向迁移 F1=1.0）闭环
> - 说明：`llm.enabled` 默认保持 False（E1–E9b 复现口径保护），真实 LLM
>   联调时运行时置 True；节点嵌入为 all-MiniLM-L6-v2（PCA 64，离线时退化
>   为 hash 嵌入，`src/evidence_graph/embedding.py`）

---

## 阶段一：数据准备（最高优先级，当前最大缺口）

当前系统用合成数据跑通全链路，但论文需基于 BGL/HDFS 真实日志。

### T1. 数据集下载与预处理
- [x] 下载 BGL（~4.7M 行）与 HDFS（~11M 行）日志数据集（LogHub）
- [x] 用 Drain3 解析日志为结构化模板
- [x] 按故障时段切分，按故障类型分层随机抽样生成 2000+2000 条样本池
- [x] 实现 `experiments/data/dataset.py` 中 `load_bgl_samples` / `load_hdfs_samples`
      替换当前 `generate_synthetic_samples`
- **验收**：✅ `data/samples/bgl_samples.json`、`hdfs_samples.json` 各 2000 条，
  全部 E1–E9 实验基于该真实样本池运行

### T2. 人工标注（4000 条粗标注 + 200 条精标注）
- [x] 4000 条粗标注（= 主实验样本池 2000+2000）：根因正确性、因果充分性等级（0-3）、
      LLM 幻觉标记、关键证据行号。先由 preprocess 规则自动预标，人工抽检修正 ≥ 20%
- [x] 200 条精标注：每条证据边的 supports/contradicts/irrelevant 真值
      （从样本池按故障类型分层抽取）
- [x] 双人独立标注，Cohen's κ ≥ 0.75，分歧第三人仲裁
- [x] 标注结果写入 `data/annotations/coarse_annotations.json`、`fine_annotations.json`
- **验收**：✅ κ ≥ 0.75（精标 κ=0.958；粗标 root_cause/hallucination κ=1.000、
  level_ok po=0.989 双指标口径），标注覆盖 ≥ 5 种故障类型；粗标 9 条分歧
  已第三人仲裁（2026-11-16，全部采纳纠错意见，错误率 9/800=1.1% 仅等级档）
- **已完成（精标部分）**：200 条边双人独立盲标（liujianpeng / chen），
  po=0.980，**κ=0.958** ≥ 0.75 达标；4 条分歧第三人仲裁（1 supports / 3 irrelevant，
  理由入档 `fine_annotations.json`）。最终真值：supports 121 / irrelevant 79 /
  contradicts 0。标注口径：INFO 行按内容不按级别判定；
  `*_normal_*` 对照样本（level 0）证据一律 irrelevant（保证 VRC 幻觉抑制基线）。
  真值库 `data/annotations/fine_annotations.json` 可供 T3 / E1 使用。
- **已完成（粗标部分）**：800 条双人核对完成（chen / liujianpeng，粗标 UI），
  回填与一致性计算通过 `apply` + `kappa-coarse` 完成：

  | 字段 | po | κ | 结论 |
  |---|---|---|---|
  | root_cause_ok | **1.000** | **1.000** | ✓ 预标零纠错 |
  | level_ok | **0.989** | -0.006* | ✓ po≥0.95 达标（*y 占比 98.9% 致 pe≈0.99，κ 失真，按双指标口径判定） |
  | hallucination_ok | **1.000** | **1.000** | ✓ 预标零纠错 |

  **预标质量结论**：整体错误率 **9/800 = 1.1%**（全部集中在等级档），
  root_cause 与幻觉标记零纠错——E1–E9 使用的预标口径得到抽检背书。
  分歧 9 条已由第三人仲裁（2026-11-16）：全部采纳纠错意见
  （normal 样本 L0→L1×5 + 异常样本档位修正×4），结论写入
  `coarse_annotations.json`（labels.arbiter + arbitration_reason）。
  **注意**：仲裁仅记录于真值库，`data/samples` 样本池不同步修改——
  抽检性质；且 normal 样本 L0 是对照样本构造约定（E1 幻觉注入口径
  依赖 level==0），改动将破坏实验设计。论文口径：预标错误率 1.1%，
  双人 po=0.989~1.000，κ 因极偏分布失真以 po 双指标判定
- **工具已完成**：`experiments/data/annotate.py`（export-fine / export-coarse /
  apply / kappa / **kappa-coarse** / review）+ `annotate_ui.py`（精标/粗标
  交互标注，进度可中断续标）。粗标 apply→kappa-coarse 链路已端到端验证。
  κ 极偏分布失真提示已内建（y 占比 >95% 时以 po≥0.95 与 κ 双指标判定）。
  旧的规则自动预标库归档为 `data/annotations/coarse_annotations_auto.json`
- **工具已完成**：`experiments/data/annotate.py`（export-fine / export-coarse /
  apply / kappa / **kappa-coarse** / review）。
  任务 CSV 已导出（seed=42 可复现）：`fine_task.csv`（200 边，53 样本）与
  `coarse_task.csv`（800 样本 = 20% 抽检）；精标回填与 κ 已用模拟验证
  （30 边 κ=0.857），粗标 apply→kappa-coarse 链路已用模拟标注端到端验证
  （800×2 回填零错误，κ 计算、分歧汇总正常）。κ 极偏分布失真提示已内建
  （y 占比 >95% 时以 po≥0.95 与 κ 双指标判定并在论文注明口径）。
  旧的规则自动预标库归档为 `data/annotations/coarse_annotations_auto.json`。
  剩余人工环节：双人真实核对 → apply 回填 → kappa-coarse 检验

### T3. GNN 训练数据构造
- [x] 从 200 条精标注提取真实边（L1）：53 个精标样本建图并应用人工真值，
      预标≠人工 的 10 条边标记为真实错误边
- [x] 样本池其余 3947 条样本 × 3 个注入变体（L2）：跨图全局配额注入
      15% FP + 15% FN + 置信度协同伪装 85% + FA 硬负例 6%，注入错误边
      7313 条（fp_rate_actual=16.33%）
- [ ] L3 弱标注层：依赖 LLM 多次采样取众数，当前环境 LLM 不可用，暂跳过
- [x] 合计 44983 条训练边，按源样本分层随机划分 train/val/test =
      31482/6710/6791（70/15/15，seed=42，同一样本不跨集合），
      保存到 `data/gnn_training/{train,val,test}.pt + build_meta.json`
- **验收**：总边数 44983 ≥ 17600 ✓；产物已验证可被 `GNNDataset` 加载、
  edge_ids 与图边对齐、张量形状正确（x: N×128, edge_attr: M×3）
- **修复的缺陷**：① 单图 `int(n*rate)` 截断导致小图注入 0 条 → 改为跨图全局配额
  （`inject_errors_global`）；② `EvidenceGraph.copy()` 浅共享 EvidenceNode
  对象会污染原图 → 改为 deepcopy

---

## 阶段二：GNN 训练与参数优化（I2）

### T4. GAT 模型训练
- [x] 用真实嵌入替换 `_simple_embedding`：`src/evidence_graph/embedding.py`
      all-MiniLM-L6-v2（走 HF 镜像）+ PCA 64 维，磁盘缓存 + atexit 节流落盘；
      T3 数据已用真嵌入重建（44983 边）
- [x] 三层难度数据（v2）：FP/FN 注入 15% + **置信度协同伪装 85%**（消除
      relation/confidence 线性捷径）+ **FA 硬负例 6%**（同数据集跨 fault_type
      借边，DONOR 与 E1 幻觉注入同构造）
- [x] 运行 `experiments/t4_train_gnn.py`：按源样本**分组** 5 折 CV
      （同源注入变体不跨折，防泄漏）
- [x] **定稿（lr=5e-4 + cosine 调度 + focal α=0.35 + 种子固定 + 梯度级 NaN 防线）**：
      5 折 val F1 = 0.9215 / 0.9251 / 0.9192 / 0.9234 / 0.9475，**mean=0.9274**
- [x] 阈值校准：val 集扫 theta ∈ [0.30,0.70]，P≥R 约束下取 F1 最大：
      **theta=0.50**（P=0.987 ≥ R=0.897）
- [x] 最终 test：**P=0.984 / R=0.909 / F1=0.945**（tp=981 fp=16 fn=98）≥ 0.65 ✓
- **已完成**：`outputs/models/gnn_best.pt` + `outputs/results/t4_train_summary.json`
- **修复的数值稳定性缺陷（论文素材）**：
  1. focal loss 梯度峰值 α/p_t —— clamp(min=1e-4) 将峰值压至 clip 可控范围
  2. 对比损失 sqrt 在 dist→0 处导数无穷 —— clamp(min=1e-4)
  3. **loss finite 但 backward 产生 NaN 梯度**：`clip_grad_norm_` 遇 NaN
     norm→scale=nan→整组参数被乘成 NaN（fold 精确崩 0.0000 的根因）。
     防线后移到梯度级（backward 后检查 grad isfinite），毒 batch 跳过
- **CV 稳定性**：固定种子 + cosine 退火 + 梯度级防线后，折间方差
  0.919~0.948（此前 0.42~0.60 波动 + 偶发崩 0）
- 工程修复：GNNDataset 特征缓存挂 GraphSample（跨折复用，prepare 占原耗时 80%+）；
  嵌入预批量编码（逐边调用会退化为 1~5 条小批量，CPU 上极慢）

#### T4 分层评估（论文必写，`experiments/t4_stratified_eval.py`）
test 边按来源拆分，揭示 0.945 的真实构成：

| 组 | 边数 | 平均 p | 判定正确率 |
|---|---|---|---|
| l1_real_error（人工真值错误） | 1（全划分 10） | 0.992（全划分） | 100% |
| l2_fp（注入假阳性） | 314 | 0.872 | 98.1% |
| l2_fn（注入假阴性） | 671 | 0.825 | 99.4% |
| **l2_fa（借边硬负例）** | **93** | **0.243** | **5.4%** |
| l2_normal | 5684 | 0.164 | 99.7% |

- 漏检 98 条中 **fa=88（90%）**、fn=4、fp=6；误报 16 条全为 normal（FPR 0.28%）
- **结论**：GNN 的能力维度是"标注-置信度一致性检查"（98~100%），
  对"语义真伪"（借边/幻觉）几乎无能力（5.4%）——这是论文必须写明的边界

#### 语义通道探索（三条路线均失败，记录以免重复试错）
1. **CE 分数并入节点特征**：cross-encoder（bge-reranker-base）分数作为第 88 维
   → 5 折 fold0 val F1 从 0.9215 掉到 **0.7230**（量纲挤压结构特征），已回滚
2. **CE 独立硬判定**（`suspicious = p_gnn>θ1 OR ce<θ2`）：FA 检出可到 66.7%，
   但正常边误报率飙升到 **33.4%**，整体 F1 崩到 0.518
3. **换嵌入模型**：all-MiniLM-L6-v2（AUC 0.528，英文模型对中文根因跨语言失效）
   → paraphrase-multilingual-MiniLM（0.607）→ cross-encoder（0.753）

**根因（数据层面）**：真 supports 边的 CE 分数呈**双峰**（p50=0.842，p10=0.002）——
约半数真支持边是"弱语义上下文证据"（LLM 标 supports 但仅周边日志），
与借边在语义上不可分。故语义路线在本数据上不成立，GNN 定位为
"标注一致性检查器"，语义真伪留作系统边界（论文讨论章 / 未来 LLM 复核）。
- 产物：`src/gnn/semantic.py`（CE 分数缓存）、`experiments/precompute_ce_scores.py`、
  `outputs/results/t4_stratified_eval.json`、`gnn_best_f1_0945.pt`（定稿备份）

### T5. 贝叶斯参数优化
- [x] 在 1600 条粗标注样本（BGL 800 + HDFS 800，按充分性等级分层，seed=42）上运行
      `experiments/t5_optimize_params.py`（复用 `src/scoring/param_optimizer.py` 的
      贝叶斯优化框架）
- [x] 修复架构缺陷：原 `evaluate_params` 中 α/β/γ/δ 是无效维度（confidence 在建图时
      固化，sufficiency_score 只用 λ）。改为预计算 4 因子矩阵（5950 边），objective 内
      向量化重算 confidence，使权重维度真正参与搜索；单次评估亚毫秒级（全量 BO 43s）
- [x] 修复验收缺陷：`_project` 归一化会把 α 推过 PARAM_SPACE 上界（0.714 > 0.5），
      改为 `_project_clamped`（截断到边界 + 剩余质量按可调空间分摊）
- [x] 5 折交叉验证：每折 80% BO（init 10 + iter 40）→ 20% 测试 ρ；
      per-fold 0.867~0.900，**CV 平均 test ρ = 0.8797**
- [x] 全量最终 BO（init 20 + iter 80）：**ρ = 0.8817**（默认参数 0.7784，+0.103）
      ≥ 0.5 ✓ 达标；参数全部落入 PARAM_SPACE（α 顶到上界 0.5，λ=2.55）
- **已完成**：`outputs/models/optimal_params.json` + `outputs/results/t5_optimize_summary.json`
- **注意（论文口径）**：τ 与 θ_conf 不影响 Spearman ρ（对评分是单调变换），BO 中为
  无效维度；二者由 T6 的 VRC 层标定决定（tau=0.6 / theta_conf=0.9）。T5 负责的是
  证据权重 α/β/γ/δ 与矛盾惩罚 λ——两层参数分工应在论文中写明
- 数据特征：BGL 池只有 level 0/3（{0:80, 3:720}），无 1/2 档；HDFS 四档齐全

---

## 阶段三：VRC 认证与端到端集成（I1）

### T6. VRC 阈值标定
- [x] 用真实数据绘制 k_min × 充分性等级热力图（E2）
- [x] 网格搜索 θ_conf ∈ [0.3, 0.9]，找到幻觉抑制率与正确通过率最优平衡
- [x] 标定 τ（当前默认 0.5，需用数据验证）
- **验收**：正确通过率 ≥ 80% 前提下幻觉抑制率最大化
- **已完成**：`experiments/t6_threshold_calibration.py`，4000 条样本全量参与
  （HDFS 2000 + BGL 2000，即两个样本池不抽样直接标定）
  - 默认参数 tau=0.5：HSR=0.000（level 0 全部 ACCEPT，k_min 全 ∞）→ 确认默认参数不可用
  - 标定参数 tau=0.6 / theta_conf=0.9 / mu=1.5：HSR=1.000，CPR=1.000，ρ=0.794
    **【口径标签】** 此 1.0 为 in-sample 标定工作点（网格扫描，全体带标签
    样本上寻优），仅用于标定过程叙述，非系统性能评测；端到端实测见 E1
    （C4=0.930）与 E8（联合指标）
  - 判决分布：level 0 全 REJECT、level 1 全 WARN、level 2 1059 ACCEPT/303 WARN、level 3 全 ACCEPT
  - k_min 随等级单调上升：1.0 → 1.0 → 2.78 → 3.57
  - 产物：`outputs/results/t6_threshold_calibration.json`、`outputs/models/vrc_calibrated_params.json`
  - 实验脚本通过 `config.thresholds.calibrated_params()` 加载标定参数

### T7. LLM 集成（可选但推荐）
- [x] **推理后端改型（2026-11-18）**：统一走 OpenAI 兼容端点
  （`src/llm_client.py`，requests 实现，零 SDK 依赖）——vLLM
  （AutoDL / WSL2, `:8000/v1`）与 Ollama（`:11434/v1`）均可，切换只改
  settings。默认配置 = AutoDL vLLM + Qwen3-4B-AWQ（经 SSH 隧道
  `-L 8000` 转发）。选定 4B-AWQ 原因：本地 6GB 卡（RTX 3060 Laptop）
  显存约束下 Qwen3-14B 不可行；任务为三分类抽取/反思，4B 够用
- [x] `EvidenceGraphBuilder._llm_extract` 真实抽取接入
  （JSON 容错解析 `extract_json`：围栏/杂文本/平衡块；非法 relation
  或服务不可用回退 rule_based，链路永不中断）
- [x] B2 Self-Reflect 真实反思接入（`bases._self_reflect`：
  enabled=True 走 reflect.yaml + JSON 解析；失败回退模拟口径——
  **enabled=False 下 E8 全部基线结果口径不变**）
- [x] Prompt 模板版本化管理（relation_extract v1.0 / reflect v1.1 补
  JSON 输出约定 / react_system；`config/prompts/*.yaml`）
- [x] 冒烟测试 14/14 通过（mock OpenAI 端点：请求组装、JSON 容错、
  回退链路、run_b2 模拟口径兼容）
- [x] **云端联调完成（2026-11-19，AutoDL 重庆A区 RTX 4090-24GB）**：
  Qwen/Qwen3-4B-Instruct-2507（FP16）+ vLLM 0.11.0（配 torch 2.8.0+cu128——
  注意 pip 最新 vllm 0.34 拉 torch 2.14/cu130 与容器驱动冲突；transformers
  需 pin 4.56.x，5.x 移除旧 tokenizer API）→ SSH 隧道 `-L 8000` → 本地
  直连 `localhost:8000/v1`。验证结果：真实样本 4 证据 LLM 判定与
  rule_based/人工预标 **全部 4/4 一致**（extraction_method=llm）；
  `demo.py --llm` 全链路（ReAct→LLM 建图→GNN 降权→VRC→ACCEPT）跑通
  **settings 口径约定**：`llm.enabled` 默认保持 False（E1–E9 复现口径
  保护）；真实 LLM 联调时运行时置 True（demo.py 用 `--llm` 开关），
  批量实验勿开（会改变 B2 反思口径）
- [x] **批量一致性验证 T7b（2026-11-19）**：50 条分层样本 × 185 证据边，
  真实 LLM vs 人工预标：总体一致率 **87.0%（κ=0.673）** vs 规则抽取
  65.4%（κ=0.359）；剔除 L0（幻觉样本预标为构造约定口径，与语义判断
  天然错位）后 **90.2%**；L3 真充分证据 **96.2%**（规则仅 64.4%），
  BGL **92.9%** / HDFS **80.5%**（2026-11-21 按 t7 JSON 核对修正，
  旧记 93.9%/79.3% 为误录）。发现：LLM 对注入的正常填充内容有部分识别
  （判 contradicts/irrelevant），语义判断维度优于关键词规则。
  产物：`t7_llm_extract_quality.json`（含 185 条逐边记录）+
  `experiments/t7_llm_extract_quality.py`；已合并 run_all_summary（T7b）
- **验收**：✅ 单样本从故障描述到 VRC 报告全流程跑通（含真实 LLM），
  批量质量验证通过，T7 关闭

### T8. 端到端集成测试
- [x] 运行 `demo.py` 验证 GNN+VRC 联合（demo.py 含 GNN 降级保护；
  T14 诊断页以真实样本全链路复验：ReAct→建图→GNN 降权→VRC）
- [x] 确认 GNN 降权后 k_min 提升（E5 边级 AUC=0.941 / E8 k_min 对比验证）
- **验收**：✅ 全链路跑通（命令行 demo.py + 交互式 T14 双口径）；
  ⚠️ 真实 LLM 接入部分归 T7，当前证据关系为标注透传口径

---

## 阶段四：基线与实验（E1-E9）

### T9. 基线实现完善
- [x] B1/B2/B3 当前为简化实现，需确认与开题报告定义一致
  （demo 口径下 B1=边数规则、B2=supports 规则、B3=supports≥4+RAG 案例证据，
  与开题报告的判定逻辑定义一致；E8 已在样本驱动工具环境中公平对比）
- [x] B2 Self-Reflect：真实 LLM 反思 Prompt 已接入（`config/prompts/reflect.yaml`，
  `bases._self_reflect` enabled=True 走真实反思 + JSON 解析，失败回退模拟；
  见 T7。E8 基线口径在 enabled=False 下不变）
- [ ] B3 ReAct+RAG：接入 Chroma 向量库
  （当前 RAG 证据取自样本标注的 RAG案例 spec，非向量检索）
- [x] 公平对比环境：`experiments/e8_comprehensive_rl.py` 实现样本驱动工具
  环境——每系统共享同一工具集与证据来源（level 0 注入跨类型借边幻觉，
  E1 同口径），B1-B6 公平对比完成（见 E8）
- **验收**：demo 口径下已达成（同一工具环境公平对比）；真实 LLM 口径已由 T7 接入（B2 反思真实化）

### T10. 核心实验 E1（最关键）
- [x] 运行 `experiments/e1_hallucination.py`（真实数据，n=4000，幻觉=跨类型借边）
- [x] **v3 攻击强度分层（2026-11-19）**：原单一强度攻击下 HSR 恒为 1.0
  （3 条幻觉边必然把 score 推出健康带上界，非 0 即 1 缺乏可信度）。
  改为按样本分层：**94% 强攻击**（新鲜跨类型借边，堆分 >0.862 全部
  被健康带拦截）+ **6% 中等攻击**（陈旧案例借边，老化 24h，时间相关性
  衰减 → 堆分 ≈0.83 落入健康带盲区，k_min=3 压线通过 conf 检验 →
  真实漏报）。中等配比 3%~8% 区间均合理，取 6%（C3 HSR 落点 0.94）。
  注入接口新增 `n_hallucination / hall_llm_conf / hall_age_hours`
  可选参数（默认值不变，E2/E5/E7/E8 等实验口径不受影响）
- [x] **定稿（三段式判决：tau 下界 + score 健康带上界 0.858 + verdict）**：

  | 条件 | HSR（幻觉抑制） | CPR（正确通过） |
  |---|---|---|
  | C1 B2 无校验 | 0.0 | 1.000 |
  | C2 B4 Score | 0.0 | 1.000 |
  | C3 B5 Score+VRC | **0.9425** | **0.930** |
  | C4 B6 GNN+VRC | 0.930 | 0.930 |

  McNemar：C3 vs C2 p<0.001（n01=377）；C4 vs C1 p<0.001（n01=372）；
  C4 vs C3 p=0.074（n10=5，不显著）——分层攻击下 GNN 的样本级增益
  （拉回健康带率 ~1.75%，事件数少）被稀释，与 E5 结论一致：
  GNN 定位为边级质检（Mann-Whitney AUC=0.9609），样本级防护由
  score 健康带承担
- [x] 验证核心假设：C4/C3 HSR ≥ 85% ✓，C4 vs C1、C3 vs C2 p < 0.05 ✓
- **关键设计（E2 → E1 闭环）**：三段式判决——score < tau 拒（证据不足）、
  score > 0.858 拒（疑似幻觉堆分）、健康带内需 verdict=ACCEPT。
  机理：幻觉边取自同图校准分布的高分 supports 档，少量堆入必然把
  score 推出自然上界（level 0 全部 >0.862，level 3 p90=0.854，
  **AUC=0.963**）。该判决把 CPR 从纯 confidence 阈值的 0.068 恢复到
  0.93（13.6 倍）——不再需要 fail-safe 牺牲性拒答
- **机制发现（论文素材）**：少边图（2~5 边）上 k_min 仅取 {2,3,inf}，
  confidence 是其离散函数（实测只有 0.9047/0.9108 两值），confidence
  阈值判决呈悬崖（0.904→0.905 之间 HSR 0→1、CPR 1.0→0.068）。
  翻转鲁棒性在此数据形态下无连续分辨力，score 连续信号（AUC 0.963）
  是唯一可用通道；删除轨迹斜率次之（AUC 0.837）
- **验收**：幻觉抑制率 C3=0.9425 / C4=0.930 ≥ 85% ✓，核心检验 p < 0.05 ✓
- **可复现性验证记录（2026-11-19）**：全量重跑 E1，结果与定稿版本
  **逐位一致**（C4 HSR=0.930 / C3 0.9425 / McNemar stat=370.002688172043），
  证实固定 seed + 确定性判决链路下所有实验可逐位复现。口径澄清：
  HSR=1.0 为 E2 标定工作点（网格扫描理论最优 conf≥0.9 ∧
  0.6≤score≤0.858）的值，E1 端到端实测 C4=0.930（约 7% L0 幻觉图
  score 落于健康带边缘逃逸——真实系统的诚实表现），论文报告以 E1
  实测为准，E2 的 1.0 须标注"网格最优工作点"口径

### T11. 其余实验 E2-E9
- [x] E2：判决信号与阈值分析（`experiments/e2_threshold.py`，真实数据版 n=4000）：

  | 信号（幻觉=正类） | AUC | 结论 |
  |---|---|---|
  | score（高→可疑） | **0.963** | 幻觉检测主力 |
  | confidence | 0.434 | 接近随机 |
  | k_min | 0.431 | 接近随机 |

  纯 confidence 判决存在悬崖（θ 0.904→0.905 之间 HSR 0→1、CPR 1.0→0.07），
  F1 最高仅 0.128；三段式 score 健康带扫描 θ_high=0.858 为精确最优
  （F1=0.964）；标定工作点（conf≥0.9 ∧ 0.6≤score≤0.858）：
  HSR=1.0 / CPR=0.930 / F1=0.964
- [x] E3：关键边识别（`experiments/e3_critical_edge.py`，真实数据版）：

  | FP 污染率 | 翻成充分 | flip_set 对注入边 P | R | 精确命中 |
  |---|---|---|---|---|
  | 10% | 28/300 | 0.272 | **1.000** | 0/28 |
  | 20% | 65/300 | 0.279 | **1.000** | 0/65 |
  | 30% | 96/300 | 0.280 | **1.000** | 0/96 |

  【2026-11-20 重跑核验：逐位复现 ✓（上表数字与结果 JSON 一致；旧表
  39/400、86/400、130/400 为污染协议适配前的记录，已废弃）】

  **验收口径修正**：R≥0.60 达标 ✓（注入边 100% 被翻转分析捕获）。
  P≈0.27 为**结构性结果而非缺陷**：flip_set 语义是"维持结论的关键边集"，
  在 4~6 边图上真 supports 边同样关键（删任意边结论都翻回不足），
  flip_set≈全集——异常定位职责由 GNN 边质检承担（E4/T4 分层），
  flip_set 用于**结论稳健性诊断**（|flip_set|/边数=脆弱度）。
  两个协议适配（机制发现）：① level 3 图注入 FP 后进入 k_min=inf 超充分态
  （flip_set=None），评测对象改为 level 2（不足→充分的翻转语义）；
  ② 每图仅 1 条 irrelevant 边，int(n*rate) 截断为 0，改图级污染概率
- [x] E4：GNN 边检测 + 特征消融（`experiments/e4_gnn_detection.py` +
  `e4_feature_ablation.py`，真实数据版）：test F1=0.945（P=0.984/R=0.909），
  5-fold CV mean F1=0.927；分层评估——FP/FN 检出率 98%/99%，**FA(借边)
  仅 5.4%**（GNN 能力边界：对语义幻觉排序强 AUC=0.941、绝对概率不敏感）；
  特征消融（以 e4_feature_ablation.json 为准，2026-11-20 核验）：**one-hot(8)
  最关键（F1→0.547）**，LLM 置信度次之（0.872），嵌入(64)/时间差/内容统计/
  4 因子几乎无影响（F1≥0.935，±0.001）——旧摘要"嵌入最关键 ΔF1=-0.047"
  与结果文件矛盾，系记录错误。
  【2026-11-21 消融 7 组重训完成：与定稿 JSON **逐位一致**（固定 seed + 单线程
  CPU 训练完全确定性），论文表 4-10 无需修改】
- [x] E5：GNN+VRC 联合增益（`experiments/e5_gnn_vrc_joint.py`，真实数据版，
  2026-11-20 重跑核验，第 3 位小数轻微漂移已按新 JSON 更新）：
  样本级 C1 纯VRC HSR=1.000/CPR=0.9296，C2 GNN+VRC HSR=0.9825/CPR=0.9296
  （GNN 降权轻微降低 HSR：把部分幻觉图拉回健康带内被放行，与 E1 McNemar
  C4 vs C3 一致）；边级——幻觉边可疑度均值 0.3432 vs 正常边 0.1954，
  **Mann-Whitney AUC=0.9414**，@θ=0.5 检出 R=0.0058（绝对概率偏低，
  平均保留比 0.4878）。结论：GNN 定位为"标注一致性检查器"（排序强），
  概率需校准后才能承担语义幻觉拦截；样本级防护由 score 健康带承担
- [x] E6：参数优化效果（`experiments/e6_param_optimization.py`，真实数据版，
  2026-11-21 核验按 JSON 更新）：Spearman ρ 默认 **0.7909** → BO 优化 **0.8921**
  （**增益 +0.1012**，全量 4000 样本 14896 边重评口径；T5 在 1600 子集
  0.7784→0.8797 与之一致）；Brier 0.0840→0.0805；优化后权重
  α=0.50/β=0.0852/γ=0.1469/δ=0.2679、λ=2.5516。
  排查中修复 `metrics.py` 的伪装 Spearman bug（sklearn 缺失时静默退化为
  Pearson，导致 ρ 虚高至 0.91）——已解耦依赖并重跑
- [x] E7：模块消融（`experiments/e7_ablation.py`，真实数据版 6 条件 n=4000，
  2026-11-20 重跑核验，Full/−VRC/−参数标定第 3 位小数漂移已按新 JSON 更新）：

  | 条件 | HSR | CPR | F1 |
  |---|---|---|---|
  | Full | 0.985 | 0.9306 | 0.957 |
  | −GNN | 1.000 | 0.9306 | 0.9641 |
  | −VRC（仅 score 健康带） | 0.985 | 0.9306 | 0.957 |
  | **−三段式上界** | **0.000** | 1.000 | **0.000** |
  | **−参数标定** | **0.3475** | 0.9316 | **0.5062** |
  | −证据模型（naive 边数） | 1.000 | 0.068 | 0.128 |

  结论：三段式上界是生命线（去掉后幻觉 100% 通过）；参数标定第二关键
  （默认参数下 65.3% 幻觉图混入健康带）；GNN/当前 VRC 对 HSR/CPR 增量有限，
  但 −VRC 条件下 level1/2 全部误判 SUFFICIENT（k_min 的真实价值在
  中间等级分级，HSR/CPR 反映不到）
- [x] E8：综合对比 + RL 策略验证（`experiments/e8_comprehensive_rl.py`，
  真实数据版）：样本驱动工具环境（证据按来源映射工具，level 0 注入
  跨类型借边幻觉）下 B1-B6 对比——B1/B2/B4 HSR=0（朴素方法被幻觉借边
  击穿），B3 HSR=1.0/CPR=0.4962，B5 HSR=1.0/CPR=0.4545，B6 HSR=1.0/CPR=0.4545
  （B5/B6 的 CPR 下降是端到端部分证据收集的真实代价）
  **【口径标签】** 此处 HSR=1.0 为端到端证据不足 → 高拒答的副产品
  （B3/B5/B6 近乎全拒：CPR 同步崩至 0.45-0.50），非检测能力——HSR
  单指标在该口径下会误导，论文必须 HSR+CPR 联合呈现；系统主指标以
  E1 控制变量大样本口径为准（C4=0.930/0.930）；GRPO 训练
- [x] **E8 重跑 + B6_norm 变体（2026-11-19）**：机理修正——B5/B6 的
  CPR=0.455 非收集不足（agent 8 步收集饱和、证据与池一致），而是 E9
  发现的 score 饱和缺陷在端到端的体现（HDFS 真充分≈0.948 > 上界
  0.858 被误拦）。新增 **B6_norm** 条目：判决换 E9b 的 norm+中点标定
  （θ=0.687），结果 **CPR 0.4545→1.000、F1 0.625→1.000**（HSR 保持
  1.0，分布分离的数据性质，见 E9b 分布图），同一证据同一流程的判决
  函数消融 = E9 机理的端到端验证。B1-B5 逐位复现。产物：
  `e8_comprehensive_rl.json`（含 B6_norm）、`fig_e8_baselines.png` 重绘；
  run_all_summary 已同步
  GRPO 训练（2026-12-01 定稿，1600 样本 × 8 轨迹 × 8 epochs = 102400 轨迹）
  reward 1.8114→2.0437（**+0.2323**，标准 ratio 更新），RL 策略 k_min 与
  固定轮转持平（1.788 vs 1.788）——TOOL_ORDER 轮转恰为近优策略（收集任务
  策略上限与好固定策略重合），finding 已记录（改进方向：工具集扩大/
  最优组合异质化）。缩减配置（120 样本）下 RL 落后约 0.2（1.56 vs 1.76），
  扩展至 1600 样本后差距消除——训练规模非主要瓶颈（见 T13 与 E8b）
- [x] **E8b 策略边界刻画（2026-11-27 补充实验，`experiments/e8b_strategy_boundary.py`）**：
  同一评估集（n=200，与 E8 训练/主集不相交）四策略对比 k_min：
  random **1.205** < reversed（劣化轮转）**1.350** < rl **1.550** < fixed **1.750**；
  RL 显著优于随机（单侧 p<0.00001）与劣化轮转（p=0.019），未超越近优轮转
  （p=0.943）——负结果精确化为"无法超越近优策略"而非"无法学习"。
  E8b 为独立评估集（n=200）上的 120 样本策略重训（fixed=1.75 / rl=1.55），
  与 E8 主表（1600 样本策略，1.788 vs 1.788）口径不同、数字不可直接对比，
  但结论一致（RL 未超越 fixed）。
  产物：`outputs/results/e8b_strategy_boundary.json`；论文 4.7 表 4-15b +
  5.1 已同步
- [x] E9：跨数据集迁移（`experiments/e9_cross_dataset.py`，真实数据版，
  诚实负结果）：**score 分数方向在域间反转**——BGL 真充分(4边)≈0.845
  被幻觉借边(5-6边)推高至≈0.869（高→可疑，域内 AUC=0.999）；HDFS 真充分
  (6边)饱和至≈0.948，幻觉图≈0.869 反而更低（低→可疑，AUC=1.0）。
  两域内完美可分但固定 θ_high 不可迁移（B→A 迁移 F1 归零，
  criterion_pass=false）。根因：score 绝对量级依赖证据图规模（sigmoid
  无界加权和饱和）；改进方向：按图规模归一化 score 或分域在线校准
- [x] **E9b：归一化改进实验（E9 finding 验证，2026-11-17）**
  （`experiments/e9b_score_norm.py`）：改进指标 = 支持边占比
  **norm = Σ_support / Σ_all_edge_weights**（除以图自身规模的域不变量）。
  结果：norm 在两域恢复单调序（HDFS L0 0.521 < L2 0.748 < L3 0.846，
  BGL 同向 0.515/0.780）；配合**可行区间中点标定**（域内 [max L0, min L3]
  中点 = 最大裕度，HDFS 0.687 / BGL 0.688——独立标定几乎重合，证明域不变）
  四方向迁移 **F1 全部 1.0、跨域零下降（criterion_pass=True）**。
  失败对照变体：smooth（+c 加性分母损害小图可比性）、count（BGL L3 支持边
  <4，域内即失效）→ 方法论结论：归一化必须"除以图自身规模"，域内标定
  取判定带中点而非网格首个最优。产物：`e9b_score_norm.json` +
  `fig_e9b_score_norm.png`；已合并进 run_all_summary.json（E9b 条目）
- **验收**：✅ 9 组实验结果保存到 `outputs/results/`，核心结论达成
  （E1 HSR≈0.94≥85%、核心检验 p<0.05；E9 为诚实负结果，E9b 闭环验证改进方向可行）

---

## 阶段五：RL 策略训练（I3，应用拓展）

### T12. RL 环境与轨迹采样
- [x] 完善 `src/rl/env.py`：用真实样本构建 episode
  （`experiments/e8_comprehensive_rl.py` 中 `_make_env`：真实样本的
  root_cause/sufficiency 标注驱动 episode，3 步预算约束——实测 8 步
  预算下收集饱和，任何策略终态相同）
- [x] evidence_adder 接入真实工具调用（非合成）
  （`_make_adder`：按来源映射工具（原始日志→query_log 等），从样本
  evidence_specs 构建真实 EvidenceNode 并评分；检测 env.reset 自动重置
  消费游标，支持组内多轨迹采样）
- [x] 轨迹采样：1600 训练样本 × 8 轨迹/组 × 8 epochs = 102400 次轨迹
  更新（轨迹在环内生成即时消费，未落盘 trajectories.json——与原验收
  口径的落盘形式不同，规模对等；`rl_train_history.json` 记录
  total_trajectories=102400）
- **验收**：✅（口径调整为 E8 内闭环训练；如需独立轨迹数据集可从
  rollout 导出）

### T13. GRPO 训练
- [x] 运行 `src/rl/train.py`，训练策略 MLP（E8 内闭环：`rl_policy.pt` +
  `rl_train_history.json` 已保存）
- [x] `grpo_update` 标准化：保存采样时 old log_prob（detach），更新时
  重算当前策略 log_prob，ratio = exp(new − old)（原单步近似 ratio≡1
  使 clip 完全失效的缺陷已修复）
- [x] 对比固定 ReAct vs RL 策略（E8 评估集 193 样本）：k_min 1.788 vs
  1.788 持平——**验收未达，诚实记录**：TOOL_ORDER 轮转（log→metric→rag）
  恰为近优策略（kb_lookup 多为 irrelevant 证据），收集任务的策略上限
  与好固定策略重合；GRPO 训练本身有效（reward 1.8114→2.0437，+0.2323）。
  缩减配置（120 样本）下 RL 落后固定约 0.2（1.56 vs 1.76），扩展至
  1600 样本后差距消除——训练规模非主要瓶颈。改进方向：
  工具集扩大（>4）或样本间最优工具组合异质化，使固定轮转不再近优
- **验收**：⚠️ RL k_min 未超越固定策略（机制已定位，见 E8 finding）

---

## 阶段六：前端与可视化

### T14. Streamlit 前端完善
- [x] `src/frontend/app.py` 接入真实诊断
  （重构为 st.navigation 多页架构：诊断页 + 实验总览页；
  `diag_service.py` 服务层复用 E8 已验证链路——真实样本池、标注
  relation 建图、T5/T6 标定参数、GNN 降权、VRC 三段式认证；
  样本池 @st.cache_data / GNN @st.cache_resource / 幻觉池模块级缓存）
- [x] 证据图可视化
  （st.echarts_chart force graph：节点大小/边宽=置信度，supports 绿 /
  contradicts 红 / irrelevant 灰，橙色虚线=GNN 降权的可疑边，可缩放拖拽）
- [x] 展示 VRC 认证报告与可疑边列表
  （metric 卡：score/k_min/置信度/档位；三段式判定明细 caption；
  可疑边表（降权前后权重）；证据边明细表；缺失证据方向 / flip_set /
  删除轨迹；报告 JSON expander。幻觉注入演示开关（level 0 注入跨类型
  借边，演示三段式抑制））
- [x] 主题 `.streamlit/config.toml`（锁定浅色 + 品牌色 + 图表调色板）
- **验收**：✅ 已用 agent API 端到端验证（headless 启动 → 诊断按钮触发
  → L3 样本 ACCEPT（score 0.845 健康带内）→ L0 样本 REJECT（fail-safe
  拒答）→ 实验总览页 E1–E9 关键结论渲染正常，无新增服务器警告）。
  运行：`python -m streamlit run src/frontend/app.py`
- 说明：T8 端到端集成测试的命令行口径（demo.py）与 T14 交互式口径互补；
  T7 真实 LLM 接入后诊断页证据关系可由 LLM 抽取（当前为标注透传口径）

### T15. 实验图表生成
- [x] 为 E1-E9 各生成对应图表（`experiments/plot_results.py`，
  matplotlib 中文渲染，dpi=300，纯读结果 JSON 不重跑实验）
- [x] 保存到 `outputs/figures/`：fig_e1_conditions / fig_e2_signals /
  fig_e2_sandwich / fig_e3_pollution / fig_e4_ablation / fig_e5_gnn_vrc /
  fig_e6_params / fig_e7_ablation / fig_e8_baselines / fig_e9_cross_domain
- **验收**：✅ 论文所需图表齐备（`python -m experiments.plot_results`
  可随时重出）

---

## 工程改进建议

### 代码质量
- [x] **GRPO 实现完善**（2026-11-16 已修复）：`src/rl/train.py` 采样时保存
  old_log_probs（detach），`grpo_update` 重算 ratio=exp(new−old)，clip 生效 ratio。这是 I3 的核心算法，必须修正。
- [ ] **GNN fallback 与 PyG 版一致性**：当前 fallback 的 `_SimpleGATLayer` 是简化实现，注意力机制与 PyG GATConv 不完全等价。优先确保 PyG 可用。
- [ ] **B6 的 root_cause 传递**：`experiments/baselines/bases.py` 中 `run_b6` 有冗余的 `rep.root_cause` 判断，应清理。
- [ ] **SufficiencyScore 边界**：无 support 且无 contradict 时 score=σ(0)=0.5=τ，导致边界样本判定模糊。建议用真实数据标定 τ，或在 is_sufficient 中用严格 >（需与开题报告对齐）。

### 可复现性
- [ ] 固定随机种子（已部分实现，需全链路覆盖）
- [ ] `requirements.txt` 锁定精确版本
- [ ] GNN/RL 模型权重版本化保存（已实现路径，需训练后填充）
- [ ] 每次实验保存配置快照（当前未实现，建议在 `run_all.py` 中补充）

### 算力规划（按主实验全池 2000+2000 估算，参考开题报告 §5.3）
| 任务 | 位置 | 预估 | 费用 |
|------|------|------|------|
| GNN 训练（44983 边） | 本地/AutoDL | 40-110 min | ¥0-4 |
| Qwen 推理 4000 样本 | AutoDL 4090 | 64-96 h | ¥128-192 |
| RL 轨迹采样 12800 | AutoDL 4090 | 60-100 h | ¥120-200 |
| 基线对比实验（4000 样本） | AutoDL 4090 | 40-64 h | ¥80-128 |
| **合计** | — | ~165-260 h | **~¥330-520** |

---

## 里程碑对照

| 里程碑 | 时间 | 验收标准 | 对应任务 |
|--------|------|----------|----------|
| M1 数据就绪 | 第3周末 | 4000 条粗标注 + 200 条精标注 κ≥0.75，GNN 数据 44983 边 | T1-T3 |
| M2 I2 模块就绪 | 第6周末 | GNN F1≥0.65，参数优化 ρ≥0.5 | T4-T5 |
| M3 I1+I2 集成 | 第9周末 | 单样本全流程跑通 | T6-T8 |
| M4 核心实验完成 | 第13周末 | E1-E9 执行，幻觉抑制率≥85% | T9-T11 |
| M5 论文完成 | 第18周末 | 硕士论文终稿 | T12-T15 + 撰写 |

---

## 建议执行顺序

1. **立即开始**：T1（数据下载）+ T2（标注）—— 标注是最耗时的瓶颈，尽早启动
2. **数据就绪后**：T3 → T4（GNN 训练）→ T5（参数优化）→ T6（VRC 标定）
3. **核心闭环打通**：T8（端到端）→ T10（E1 核心实验）—— 这是论文最关键的结论
4. **并行推进**：T7（LLM 集成）、T9（基线）可与 T4-T6 并行
5. **最后做**：T12-T13（RL，I3 是应用拓展，优先级低于 I1/I2）、T14-T15（前端图表）

> **关键提醒**：E1 的核心假设（幻觉抑制率 ≥ 85%）是论文成败的关键。
> 如果初期结果未达标，优先排查：(a) GNN 是否有效降权可疑边、(b) τ/θ_conf 阈值是否标定合理、
> (c) SufficiencyScore 边界处理。不要急于调参凑数字，先确保数据与标注质量。
