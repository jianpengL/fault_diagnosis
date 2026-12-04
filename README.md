# 面向证据溯源的运维故障诊断因果鲁棒性认证方法

> 硕士论文原型项目。3 个创新点围绕 `k_min` 形成「检测 → 认证 → 优化」闭环：
> **I1** VRC 因果鲁棒性认证（核心理论） · **I2** GNN 证据关系质量评估（核心方法） · **I3** k_min 作 RL 奖励的证据收集策略优化（应用拓展）。

## 快速开始

### 环境要求
- Python 3.10+
- PyTorch（CPU/GPU 均可）。若当前环境未装 torch，`demo.py` 会自动跳过 GNN 模块继续运行；
  需要 GNN 检测时请使用已配置环境：`conda activate fault_diagnosis`
- 推荐：PyTorch Geometric、bayesian-optimization、scipy、sklearn（缺失时代码自动退化）

### 安装
```bash
pip install -r requirements.txt
```

### 运行 Demo（无需任何外部数据/模型）
```bash
# 单案例端到端诊断
python demo.py --desc "order-service 频繁 OOM 重启，堆内存持续上涨至 94%"

# 5 个内置样例
python demo.py

# 禁用 GNN（仅 VRC）
python demo.py --no-gnn

# 启用真实 LLM（OpenAI 兼容端点，默认 vLLM + Qwen3-4B-AWQ，见 TASKS.md T7）
python demo.py --llm
```

Demo 流水线：`故障描述 → ReAct证据收集 → 证据图构建 → GNN降权 → VRC认证 → 报告`

### 真实数据预处理（BGL / HDFS）
```bash
# 把 LogHub 全量原始日志解压到 data/raw/{bgl,hdfs}
# 仓库自带 data/loghub/*_2k.log 只有 2000 行，仅供调试解析器
# 默认按故障类型分层随机抽样，生成 2000 条样本池
python -m experiments.data.preprocess --dataset hdfs --raw data/raw/hdfs --n 2000 --full-scan
python -m experiments.data.preprocess --dataset bgl  --raw data/raw/bgl  --n 2000 --max-sessions 20000
```

`--full-scan`（HDFS 专用）：按 `anomaly_label.csv` 预筛目标 block（全部异常块 + 抽样正常块），
然后扫描全部 11M 行日志，保证抽样基数覆盖 575,061 个 block，同时避免把 57 万个会话全部读入内存。
不传该参数时按 `max_sessions = n×20` 提前截断（只适合调试）。
产出 `data/samples/{hdfs,bgl}_samples.json`（及 `.meta.json` 记录数据来源与参数）。
`load_hdfs_samples()` / `load_bgl_samples()` 会优先读取该文件，不存在时回退到 2k 样例。
HDFS 自动读取 `anomaly_label.csv` 作为 block 级标签，BGL 使用日志首列告警标签；
主实验直接使用全部 2000 条样本池（各对比系统同输入，满足配对检验前提）；
`experiments.data.dataset.stratified_sample` 仅用于阈值标定等子抽样场景。

充分性等级由 `_sufficiency_level()` 统一判定：`score = Σ 置信度 × 角色权重`
（直接症状 1.0 / 致病因素 0.75 / 历史先例 0.45 / 上下文 0），切点 1.6 / 1.1 / 0.7
对应 3 / 2 / 1 级；无真实证据的对照样本固定为 0 级。实跑分布：

| 数据集 | 样本池 | level 0 | 1 | 2 | 3 | 故障类型 |
| --- | --- | --- | --- | --- | --- | --- |
| HDFS | 2000（22,838 会话，全量 11M 行） | 200 | 307 | 1362 | 131 | service_crash 971 / network 959 / disk 70 |
| BGL | 2000（20,000 告警窗口） | 200 | 0 | 0 | 1800 | memory 878 / network 878 / service_crash 244 |

BGL 的等级集中在 3 级是数据特性：告警窗口恒有「症状 + 硬件/内核指标 + 全局先例」三类证据
（分数恒为 0.90+0.525+0.26≈1.69 > 1.6），结构同质；E2 的四级等级相关性分析以 HDFS 为主，
BGL 用于二分类（0 vs ≥1）与跨数据集迁移。
常用参数：`--window-min`（BGL 故障窗口）、`--max-lines-per-session`（HDFS 每 block 行数上限）、
`--max-lines`（调试时限制读取行数）、`--no-drain`（禁用 Drain3，改用正则掩码模板）、
`--no-stratified`（关闭分层抽样，退回按严重度取前 N）。

### VRC 阈值标定（T6，必须在判决类实验前执行）
```bash
python -m experiments.t6_threshold_calibration --n 2000   # 每个数据集全量 2000 条，共 4000 条
```
默认参数 `tau=0.5` 会让零支持证据的样本恰好过线（`σ(0)=0.5`），真实数据上
**level 0 样本会被全部 ACCEPT**，导致幻觉抑制率虚高为 0。标定后（4000 条样本）：

| 参数 | tau | theta_conf | mu | HSR | CPR | ρ |
| --- | --- | --- | --- | --- | --- | --- |
| 默认 | 0.50 | 0.50 | 3.0 | 0.000 | 1.000 | 0.794 |
| 标定 | 0.60 | 0.90 | 1.5 | **1.000** | **1.000** | 0.794 |

产物 `outputs/models/vrc_calibrated_params.json`，实验脚本用
`from config.thresholds import calibrated_params` 加载；文件缺失时自动回退默认参数。

### 运行实验
```bash
# 单个实验
python experiments/run_all.py --exp E1

# 全部 9 组实验
python experiments/run_all.py --exp all
```

结果保存到 `outputs/results/`。

### 运行测试
```bash
PYTHONPATH=tests:. python -c "
import inspect
for mn in ['test_scoring','test_vrc','test_gnn','test_evidence_graph']:
    m=__import__(mn)
    for n,o in inspect.getmembers(m,inspect.isfunction):
        if n.startswith('test_'): getattr(m,n)();print('PASS',mn+'.'+n)
"
```

### 启动前端
```bash
streamlit run src/frontend/app.py
```

## 项目结构

```
config/          全局配置、阈值、Prompt 模板
src/
  agent/         ReAct Agent 引擎 + 工具定义 + 状态
  tool_filter/   故障分类 + 工具约束
  evidence_graph/ 证据图数据结构 + 构建器 + 可视化
  scoring/       4因子评分 + SufficiencyScore + 贝叶斯参数优化
  gnn/           GAT 模型 + 特征 + 数据集 + 训练 + 推理
  vrc/           VRC 认证（置信度/情景A/情景B/主流程/联合判决）
  rl/            GRPO 环境 + 策略网络 + 轨迹采样 + 训练
  frontend/      Streamlit 交互界面
experiments/     数据生成 + 基线 + E1-E9 实验脚本 + run_all
tests/           单元测试
demo.py          端到端 demo 入口
```

## 核心概念

- **因果鲁棒性 k_min**：使因果充分性判定结论翻转所需翻转的最小证据边数。k_min 越大结论越鲁棒。
- **VRC 认证**：零 LLM 参与，在证据图上执行最小翻转扰动分析，输出 k_min + 置信度 + 联合判决（ACCEPT/WARN/REJECT）。
- **GNN 边质量检测**：GAT 预测 LLM 标注的可疑边并降权，提升 VRC 输入质量。
- **RL 证据收集**：以 k_min 为奖励信号，GRPO 训练策略网络主动选择高鲁棒性证据收集序列。

## 当前状态与待办

全部 15 项任务（T1–T15）与 9 组实验（E1–E9b）已完成，主链路基于
BGL/HDFS 真实数据：GNN F1=0.945、E1 幻觉抑制率 0.930、E9b 跨域迁移
F1=1.0、T7b 真实 LLM 一致率 87.0%。剩余为论文撰写类工作——详见
**[TASKS.md](TASKS.md)** 与 **[PROJECT_REPORT.md](PROJECT_REPORT.md)**。
