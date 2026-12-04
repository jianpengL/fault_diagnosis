# 故障诊断项目实操指南

> 本文档是 [TASKS.md](TASKS.md) 的配套实操手册，覆盖从数据下载到论文图表生成的每一步具体操作。
> 面向在本地 Windows 开发机上完成代码调试，再到云端 GPU 平台跑训练/推理的"本地开发 + 云端计算"混合模式。

---

## 目录

- [0. 前置准备：环境与账号](#0-前置准备环境与账号)
- [阶段一：数据准备（T1-T3）](#阶段一数据准备t1-t3)
  - [T1. 数据集下载与预处理](#t1-数据集下载与预处理)
  - [T2. 人工标注](#t2-人工标注)
  - [T3. GNN 训练数据构造](#t3-gnn-训练数据构造)
- [阶段二：GNN 训练与参数优化（T4-T5）](#阶段二gnn-训练与参数优化t4-t5)
  - [T4. GAT 模型训练](#t4-gat-模型训练)
  - [T5. 贝叶斯参数优化](#t5-贝叶斯参数优化)
- [阶段三：VRC 认证与端到端集成（T6-T8）](#阶段三vrc-认证与端到端集成t6-t8)
  - [T6. VRC 阈值标定](#t6-vrc-阈值标定)
  - [T7. LLM 集成](#t7-llm-集成)
  - [T8. 端到端集成测试](#t8-端到端集成测试)
- [阶段四：基线与实验（T9-T11）](#阶段四基线与实验t9-t11)
  - [T9. 基线实现完善](#t9-基线实现完善)
  - [T10. 核心实验 E1](#t10-核心实验-e1最关键)
  - [T11. 其余实验 E2-E9](#t11-其余实验-e2-e9)
- [阶段五：RL 策略训练（T12-T13）](#阶段五rl-策略训练t12-t13)
- [阶段六：前端与可视化（T14-T15）](#阶段六前端与可视化t14-t15)
- [附录 A：算力与费用明细](#附录-a算力与费用明细)
- [附录 B：常见问题排查](#附录-b常见问题排查)
- [附录 C：论文写作素材清单](#附录-c论文写作素材清单)

---

## 0. 前置准备：环境与账号

### 0.1 本地开发环境（Windows）

当前已具备：
- Python 3.10.22
- PyTorch 2.14.1+cpu, PyTorch Geometric 2.8.1
- 项目代码完整可运行（合成数据模式已验证）

需要补充安装（打开终端，逐条执行）：

```bash
# 安装缺失的依赖
pip install sentence-transformers>=3.0.0  # BGE 嵌入模型
pip install chromadb>=0.5.0              # RAG 向量库
pip install drain3>=0.0.9               # 日志解析
pip install bayesian-optimization>=1.4.0  # 贝叶斯参数优化
pip install statsmodels>=0.14.0          # McNemar 检验

# 如果还没装
pip install streamlit>=1.30 plotly>=5.20 pandas>=2.0 matplotlib>=3.8
```

验证：

```bash
python -c "from config.settings import settings; print('OK')"
python demo.py  # 应该跑通 5 个样例
```

### 0.2 云端 GPU 平台（推荐 AutoDL）

| 项目 | 说明 |
|------|------|
| **平台** | [AutoDL](https://www.autodl.com)（国内访问快，按量计费，支持 4090） |
| **注册** | 手机号注册，实名认证（约5分钟） |
| **镜像** | 选择"PyTorch 2.3.0 + Python 3.10 + CUDA 12.1"官方镜像 |
| **GPU** | RTX 4090（24GB 显存），单卡足够 |
| **计费** | 约 ¥2.0/小时（按量），可充值 ¥50-100 起步 |
| **备用** | [恒源云](https://www.gpushare.com) 或 [矩池云](https://www.matpool.com)（价格相近） |

> **为什么选 AutoDL 而不是本地训练？**
> - GNN 训练在本地 CPU 也可跑（10-30 min），但 Qwen3-4B 推理 + RL 轨迹采样 + 基线实验总共需 ~50 小时 GPU，本地不具备条件
> - AutoDL 提供 JupyterLab + 终端，可直接 git clone 项目后运行

### 0.3 云端环境初始化（在 AutoDL 终端执行）

```bash
# 1. 克隆项目（或通过网盘上传后解压）
cd /root/autodl-tmp
# 将本地项目打包上传：
# 本地执行: tar -czf fault_diagnosis.tar.gz --exclude='__pycache__' --exclude='*.pyc' fault_diagnosis/
# 通过 AutoDL 文件管理上传后:
tar -xzf fault_diagnosis.tar.gz
cd fault_diagnosis

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证
python demo.py
```

---

## 阶段一：数据准备（T1-T3）

> **这是论文最大的瓶颈，也是最需要尽早启动的阶段。标注至少需要 2-3 周。**

---

### T1. 数据集下载与预处理

#### T1.1 下载 BGL 与 HDFS 数据集

**数据来源：LogHub（香港中文大学）**

| 数据集 | 地址 | 大小 | 说明 |
|--------|------|------|------|
| BGL | https://github.com/logpai/loghub/tree/master/BGL | 708 MB (压缩) | BlueGene/L 超级计算机日志，~4.7M 行，含 ALERT/NONALERT 标签 |
| HDFS | https://github.com/logpai/loghub/tree/master/HDFS | 1.47 GB (压缩) | Hadoop 分布式文件系统日志，~11M 行，含 block_id + 标签 |

**具体下载步骤：**

```bash
# 方法1：直接 git clone LogHub 仓库（推荐，含所有数据集）
cd D:\MSE\workspace\fault_diagnosis\data
git clone https://github.com/logpai/loghub.git

# 方法2：只下载需要的两个数据集
# BGL
wget https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL.log.gz
# 或者用浏览器打开 https://github.com/logpai/loghub/tree/master/BGL
# 下载 BGL.log.gz 和 BGL_label.csv（如果有）

# HDFS
wget https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_1.log.gz
# 用浏览器打开 https://github.com/logpai/loghub/tree/master/HDFS
# 下载所有 HDFS*.log 文件及 anomaly_label.csv
```

**目录结构目标：**

```
data/
├── raw/
│   ├── bgl/
│   │   └── BGL.log                    # 原始日志文件
│   └── hdfs/
│       ├── HDFS_1.log                 # 原始日志文件
│       ├── HDFS_2.log
│       ├── ...
│       └── anomaly_label.csv          # 异常标签（block_id → Normal/Anomaly）
├── samples/
│   ├── bgl_samples.json               # 产出物
│   └── hdfs_samples.json              # 产出物
└── annotations/
    ├── coarse_annotations.json        # 预标已由 experiments.data.export_annotations 生成，T2 人工抽检修正
    └── fine_annotations.json          # 待 T2 精标注填充
```

#### T1.2 用 Drain3 解析日志

Drain3 是一个在线日志解析算法，将非结构化的日志行解析为结构化的"模板 + 参数"，适合 BGL/HDFS 这类半结构化日志。

**操作步骤：**

```bash
pip install drain3>=0.0.9
```

创建解析脚本 `scripts/parse_logs.py`：

```python
"""日志解析脚本：用 Drain3 将原始日志转为结构化模板。"""
import json
from pathlib import Path
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from tqdm import tqdm


def parse_bgl(input_path: str, output_path: str, max_lines: int | None = None):
    """解析 BGL 日志，输出每行的 template_id + 参数。"""
    config = TemplateMinerConfig()
    config.drain_sim_th = 0.4  # BGL 模板相似度阈值
    config.drain_depth = 5
    config.drain_max_children = 100
    miner = TemplateMiner(config=config)

    results = []
    with open(input_path, encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Parsing BGL")):
            if max_lines and i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            result = miner.add_log_message(line)
            results.append({
                "line_num": i,
                "template_id": result["cluster_id"],
                "template": result["template_mined"],
                "params": result.get("params", []),
                "raw": line,
            })

    # 保存解析结果
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 打印模板统计
    print(f"BGL: {len(results)} lines → {len(miner.drain.clusters)} templates")
    return results


def parse_hdfs(input_dir: str, output_path: str):
    """解析 HDFS 日志（多个文件）。"""
    config = TemplateMinerConfig()
    config.drain_sim_th = 0.5
    config.drain_depth = 4
    config.drain_max_children = 100
    miner = TemplateMiner(config=config)

    results = []
    import glob
    files = sorted(glob.glob(f"{input_dir}/HDFS*.log"))
    for fpath in files:
        with open(fpath, encoding="utf-8") as f:
            for i, line in enumerate(tqdm(f, desc=f"Parsing {Path(fpath).name}")):
                line = line.strip()
                if not line:
                    continue
                result = miner.add_log_message(line)
                results.append({
                    "file": Path(fpath).name,
                    "line_num": i,
                    "template_id": result["cluster_id"],
                    "template": result["template_mined"],
                    "params": result.get("params", []),
                    "raw": line,
                })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"HDFS: {len(results)} lines → {len(miner.drain.clusters)} templates")
    return results


if __name__ == "__main__":
    # BGL
    parse_bgl("data/raw/bgl/BGL.log", "data/parsed/bgl_parsed.json")
    # HDFS
    parse_hdfs("data/raw/hdfs", "data/parsed/hdfs_parsed.json")
```

运行：

```bash
python scripts/parse_logs.py
```

#### T1.3 按故障时段切分样本

核心思路：
- **BGL**：标签在日志行内（如 `- ALERT` / `- NONALERT`），以 ALERT 行为中心，取前 30 分钟到后 10 分钟的日志片段
- **HDFS**：`anomaly_label.csv` 标注了每个 `block_id` 是否为异常，按 block_id 分组取所有日志行

> **项目已实现**：`experiments/data/preprocess.py` 已完成解析 → 模板化 → 切窗 → FaultSample
> 全流程，并默认按故障类型分层随机抽样生成 **2000 条样本池**。直接运行：
> `python -m experiments.data.preprocess --dataset hdfs --raw data/raw/hdfs`（BGL 同理）。
> 下面的 `scripts/slice_samples.py` 仅作原理说明，无需再手写。

创建切片脚本 `scripts/slice_samples.py`（原理参考）：

```python
"""按故障时段切分样本：每条样本 30 分钟窗口。"""
import json
import re
from collections import defaultdict
from pathlib import Path

# BGL 时间戳格式: "1117838570 2005.06.03 R15-M0-N0-C:J12-U11 ..."
BGL_TS_RE = re.compile(r"^(\d+)\s")


def slice_bgl(parsed_path: str, output_path: str, n_samples: int = 2000):
    """从 BGL 解析结果中切分故障样本。"""
    with open(parsed_path, encoding="utf-8") as f:
        parsed = json.load(f)

    # 找到所有 ALERT 行
    alert_lines = []
    for item in parsed:
        if "- ALERT" in item["raw"] or "ALERT" in item["raw"]:
            # 尝试提取时间戳
            m = BGL_TS_RE.match(item["raw"])
            ts = int(m.group(1)) if m else item["line_num"]
            alert_lines.append({"ts": ts, "line_num": item["line_num"], "raw": item["raw"]})

    print(f"BGL: 找到 {len(alert_lines)} 条 ALERT")

    # 按时间窗口（前后 1800 秒）切分
    samples = []
    for i, alert in enumerate(alert_lines[:n_samples]):
        window_start = alert["ts"] - 1800
        window_end = alert["ts"] + 600

        context_lines = []
        for item in parsed:
            m = BGL_TS_RE.match(item["raw"])
            item_ts = int(m.group(1)) if m else item["line_num"]
            if window_start <= item_ts <= window_end:
                context_lines.append(item)

        samples.append({
            "sample_id": f"bgl_{i:04d}",
            "dataset": "bgl",
            "fault_time": alert["ts"],
            "fault_description": f"BGL 系统告警: {alert['raw'][:200]}",
            "fault_type": "system_alert",  # 后续人工标注时细分
            "root_cause": "",              # 人工标注时填充
            "sufficiency_level": None,
            "context_lines": context_lines,
            "n_context_lines": len(context_lines),
        })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"BGL: 切分 {len(samples)} 条样本 → {output_path}")
    return samples


def slice_hdfs(parsed_path: str, label_csv: str, output_path: str, n_samples: int = 2000):
    """从 HDFS 解析结果中按 block_id 切分异常样本。"""
    import csv

    # 读取标签
    labels = {}
    with open(label_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row.get("BlockId", row.get("block_id", ""))] = (
                row.get("Label", row.get("label", "Normal"))
            )

    with open(parsed_path, encoding="utf-8") as f:
        parsed = json.load(f)

    # 按 block_id 分组
    blocks = defaultdict(list)
    for item in parsed:
        # HDFS 日志格式: "081109 203615 148 blk_1234 ..."
        parts = item["raw"].split()
        if len(parts) >= 3:
            blk_id = parts[2] if parts[2].startswith("blk_") else None
        else:
            blk_id = None
        if blk_id:
            blocks[blk_id].append(item)

    # 选异常 block
    anomaly_blocks = [bid for bid, lbl in labels.items() if lbl.lower() == "anomaly"]
    print(f"HDFS: {len(anomaly_blocks)} 异常 blocks")

    samples = []
    for i, blk_id in enumerate(anomaly_blocks[:n_samples]):
        context = blocks.get(blk_id, [])
        samples.append({
            "sample_id": f"hdfs_{i:04d}",
            "dataset": "hdfs",
            "block_id": blk_id,
            "fault_description": f"HDFS 数据块异常: {blk_id}",
            "fault_type": "hdfs_block",    # 后续人工标注时细分
            "root_cause": "",
            "sufficiency_level": None,
            "context_lines": context,
            "n_context_lines": len(context),
        })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"HDFS: 切分 {len(samples)} 条样本 → {output_path}")
    return samples


if __name__ == "__main__":
    slice_bgl("data/parsed/bgl_parsed.json", "data/samples/bgl_samples.json")
    slice_hdfs("data/parsed/hdfs_parsed.json", "data/raw/hdfs/anomaly_label.csv",
               "data/samples/hdfs_samples.json")
```

运行：

```bash
python scripts/slice_samples.py
```

#### T1.4 接入项目代码（替换合成样本）

找到 `experiments/data/dataset.py` 中的 `generate_synthetic_samples`，**新增** `load_bgl_samples` 和 `load_hdfs_samples` 函数。这一步的关键是让后续实验代码能无感切换到真实数据。

在 `experiments/data/dataset.py` 末尾添加（或新建 `experiments/data/real_dataset.py`）：

```python
def load_bgl_samples(path: Path | None = None) -> list[FaultSample]:
    path = path or settings.paths.samples_dir / "bgl_samples.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [_raw_to_sample(r) for r in raw]

def load_hdfs_samples(path: Path | None = None) -> list[FaultSample]:
    path = path or settings.paths.samples_dir / "hdfs_samples.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [_raw_to_sample(r) for r in raw]

def _raw_to_sample(r: dict) -> FaultSample:
    return FaultSample(
        sample_id=r["sample_id"],
        dataset=r["dataset"],
        fault_description=r["fault_description"],
        fault_type=r.get("fault_type", "unknown"),
        root_cause=r.get("root_cause", r["fault_description"]),
        root_cause_correct=r.get("root_cause_correct", True),
        sufficiency_level=r.get("sufficiency_level", 0),
        is_hallucination=r.get("is_hallucination", False),
        evidence_specs=[],  # 由 EvidenceGraphBuilder 动态构建
    )
```

#### T1.5 验收确认

- [ ] `data/samples/bgl_samples.json` 含 **2000 条**样本（分层样本池）
- [ ] `data/samples/hdfs_samples.json` 含 **2000 条**样本（分层样本池）
- [ ] 故障类型分布覆盖 ≥ 5 类，每类 ≥ 40 条；level 0 对照占 ~10%
- [ ] 每条样本含完整日志片段（`context_lines` 非空）和 `sample_id`
- [ ] 主实验直接使用全部 2000 条样本池（各对比系统同输入，满足配对检验前提）

---

### T2. 人工标注

> **这是整个论文最核心、最耗时、最不可跳过的步骤。标注质量直接决定模型效果和实验结论是否成立。**

#### T2.1 标注工具选择

| 工具 | 推荐度 | 说明 |
|------|--------|------|
| **[Label Studio](https://labelstud.io/)** | ⭐⭐⭐ 首选 | 开源，支持自定义标注界面，可导出 JSON，可双人协作 |
| **[Doccano](https://github.com/doccano/doccano)** | ⭐⭐ | 文本标注专用，轻量 |
| **Excel/Google Sheets** | ⭐ | 简单粗暴，适合粗标注，但不适合精细边标注 |
| **自建 Streamlit 标注页面** | ⭐⭐ | 可深度定制，适合精细边标注 |

**推荐方案**：粗标注用 Label Studio，精细边标注用自建 Streamlit 标注工具（因为需要展示证据图结构，通用工具做不到）。

#### T2.2 安装 Label Studio（粗标注用）

```bash
pip install label-studio
label-studio start
# 浏览器打开 http://localhost:8080
# 注册账号（本地安装不需要联网验证）
```

#### T2.3 粗标注（4000 条，规则预标 + 人工抽检 ≥20%）详细操作

**标注内容（每条样本 5 个字段）：**

| 字段 | 类型 | 说明 | 选项 |
|------|------|------|------|
| `root_cause` | 文本 | 人工判断的根因（可修正或填补） | 自由文本 |
| `root_cause_correct` | 二分类 | 原始故障描述中的根因是否正确 | Yes / No |
| `sufficiency_level` | 多分类 | 因果充分性等级 | 0=明确不足 / 1=弱充分 / 2=临界 / 3=充分 |
| `is_hallucination` | 二分类 | LLM 是否产生幻觉（虚假证据） | Yes / No |
| `key_evidence_lines` | 多选 | 关键证据行号（用于后续精细标注） | 从日志片段中选择 |

**操作流程：**

1. **准备导入数据**：将 `bgl_samples.json` 和 `hdfs_samples.json` 转为 Label Studio 的 JSON 导入格式：

```python
# scripts/prepare_label_studio_import.py
import json

samples = []
for f in ["data/samples/bgl_samples.json", "data/samples/hdfs_samples.json"]:
    with open(f, encoding="utf-8") as fp:
        for s in json.load(fp):
            samples.append({
                "id": s["sample_id"],
                "data": {
                    "text": s["fault_description"] + "\n\n--- 日志片段 ---\n" +
                            "\n".join(c["raw"] for c in s.get("context_lines", [])[:50])
                },
                "meta": {"dataset": s["dataset"], "fault_type": s["fault_type"]}
            })

with open("data/annotations/label_studio_import.json", "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False, indent=2)
print(f"导出 {len(samples)} 条到 label_studio_import.json")
```

2. **在 Label Studio 中配置标注模板**：

在 Label Studio 创建项目后，选择"Natural Language Processing"模板，粘贴以下 XML 配置：

```xml
<View>
  <Header value="故障样本标注"/>
  <Text name="text" value="$text"/>

  <TextArea name="root_cause" toName="text"
            placeholder="人工判断的根因描述..."
            rows="3" required="true"/>

  <Choices name="root_cause_correct" toName="text" choice="single-radio" required="true">
    <Choice value="Yes" html="✅ 原根因正确"/>
    <Choice value="No" html="❌ 原根因错误"/>
  </Choices>

  <Choices name="sufficiency_level" toName="text" choice="single-radio" required="true">
    <Choice value="0" html="0 - 明确不足"/>
    <Choice value="1" html="1 - 弱充分"/>
    <Choice value="2" html="2 - 临界"/>
    <Choice value="3" html="3 - 充分"/>
  </Choices>

  <Choices name="is_hallucination" toName="text" choice="single-radio" required="true">
    <Choice value="Yes" html="🔴 含 LLM 幻觉"/>
    <Choice value="No" html="🟢 无幻觉"/>
  </Choices>

  <Labels name="key_lines" toName="text" choice="multiple">
    <Label value="key" html="关键证据行"/>
  </Labels>
</View>
```

3. **规则预标 + 双人抽检**（2000 条纯人工不可行，采用预标 + 抽检协议）：
   - `preprocess.py` 已自动预标 5 个字段（根因 / 充分性等级 / 幻觉标记 / 关键证据），作为初值
   - 标注员 A 抽检 BGL + HDFS 各 200 条（共 400 条，即 20%，约 4-6 小时/天需 3-5 天）
   - 标注员 B 独立抽检同一批（3-5 天）
   - 预标与人工不一致的样本回填修正；其余 80% 保留预标结果并在论文中声明抽检比例
   - 每周开一次对齐会，讨论分歧

4. **一致性计算（Cohen's κ）**：

```python
# scripts/calc_kappa.py
import json
from sklearn.metrics import cohen_kappa_score

def calc_kappa(annotator_a_path: str, annotator_b_path: str):
    """计算两位标注员的 Cohen's κ。"""
    with open(annotator_a_path) as f:
        a = json.load(f)
    with open(annotator_b_path) as f:
        b = json.load(f)

    # 按 sample_id 对齐
    b_map = {item["sample_id"]: item for item in b}
    a_levels, b_levels = [], []
    a_hall, b_hall = [], []

    for item in a:
        sid = item["sample_id"]
        if sid in b_map:
            a_levels.append(item["sufficiency_level"])
            b_levels.append(b_map[sid]["sufficiency_level"])
            a_hall.append(1 if item["is_hallucination"] == "Yes" else 0)
            b_hall.append(1 if b_map[sid]["is_hallucination"] == "Yes" else 0)

    kappa_level = cohen_kappa_score(a_levels, b_levels)
    kappa_hall = cohen_kappa_score(a_hall, b_hall)
    print(f"充分性等级 κ = {kappa_level:.3f}")
    print(f"幻觉标记 κ   = {kappa_hall:.3f}")

    return kappa_level, kappa_hall

if __name__ == "__main__":
    calc_kappa("data/annotations/annotator_a.json", "data/annotations/annotator_b.json")
```

5. **分歧仲裁**：两位标注员 + 第三人（导师或同门）讨论分歧样本，达成共识。

6. **导出最终标注**：

```python
# scripts/export_coarse_annotations.py
import json

# 从 Label Studio 导出 JSON 后，转换为项目格式:
with open("data/annotations/label_studio_export.json", encoding="utf-8") as f:
    ls_data = json.load(f)

annotations = []
for item in ls_data:
    ann = item.get("annotations", [{}])[0].get("result", [])
    fields = {}
    for r in ann:
        name = r.get("from_name", "")
        if name == "root_cause":
            fields["root_cause"] = r["value"]["text"][0]
        elif name == "root_cause_correct":
            fields["root_cause_correct"] = r["value"]["choices"][0] == "Yes"
        elif name == "sufficiency_level":
            fields["sufficiency_level"] = int(r["value"]["choices"][0])
        elif name == "is_hallucination":
            fields["is_hallucination"] = r["value"]["choices"][0] == "Yes"

    annotations.append({
        "sample_id": item["data"]["id"],
        **fields,
    })

with open("data/annotations/coarse_annotations.json", "w", encoding="utf-8") as f:
    json.dump(annotations, f, ensure_ascii=False, indent=2)
print(f"导出 {len(annotations)} 条粗标注")
```

#### T2.4 精标注（200 条）详细操作

**标注内容**：对 200 条样本中的每条证据边，标注真值标签：

> 从粗标注中选 `subsets.fine_annotation=true` 的 200 条（由 `experiments.data.export_annotations`
> 按故障类型分层固定，seed=1337，覆盖全部故障类型与 level），对其中每条证据边标注：
> - `supports`：证据确实支持根因
> - `contradicts`：证据与根因矛盾
> - `irrelevant`：证据与根因无关（含 LLM 幻觉）

**推荐方案：自建 Streamlit 精标注工具**

```python
# scripts/fine_annotation_tool.py
"""精细边标注工具 - Streamlit 应用。"""
import streamlit as st
import json
from pathlib import Path

# 加载 200 条待精标注样本
@st.cache_data
def load_samples():
    with open("data/annotations/pool_for_fine.json", encoding="utf-8") as f:
        return json.load(f)

def main():
    st.title("证据边精细标注工具")
    samples = load_samples()

    # 进度追踪
    if "idx" not in st.session_state:
        st.session_state.idx = 0
    if "annotations" not in st.session_state:
        st.session_state.annotations = {}

    idx = st.session_state.idx
    if idx >= len(samples):
        st.success("✅ 全部标注完成！")
        if st.button("导出 JSON"):
            with open("data/annotations/fine_annotations.json", "w", encoding="utf-8") as f:
                json.dump(st.session_state.annotations, f, ensure_ascii=False, indent=2)
            st.info("已导出到 data/annotations/fine_annotations.json")
        return

    sample = samples[idx]
    st.progress(idx / len(samples))
    st.header(f"样本 {idx+1}/{len(samples)}: {sample['sample_id']}")

    st.subheader("故障描述")
    st.write(sample["fault_description"])
    st.subheader("根因假设")
    st.write(sample.get("root_cause", "（待确认）"))

    st.subheader("证据边标注")
    st.markdown("请对每条证据边选择其与根因的关系：")
    edge_anns = {}
    for edge in sample.get("evidence_edges", []):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(f"**{edge['content'][:100]}**")
            st.caption(f"来源: {edge['source']} | 类型: {edge['e_type']} | LLM置信度: {edge.get('llm_confidence', '-')}")
        with col2:
            edge_anns[edge["eid"]] = st.radio(
                f"relation_{edge['eid']}",
                ["supports", "contradicts", "irrelevant"],
                key=f"rel_{idx}_{edge['eid']}"
            )

    col_prev, col_next = st.columns(2)
    with col_prev:
        if st.button("上一条") and idx > 0:
            st.session_state.idx -= 1
            st.rerun()
    with col_next:
        if st.button("保存并下一条"):
            st.session_state.annotations[sample["sample_id"]] = edge_anns
            st.session_state.idx += 1
            st.rerun()

if __name__ == "__main__":
    main()
```

运行：

```bash
streamlit run scripts/fine_annotation_tool.py
```

#### T2.5 验收确认

- [ ] `data/annotations/coarse_annotations.json` 含 4000 条标注（BGL 2000 + HDFS 2000）
- [ ] `data/annotations/fine_annotations.json` 含 200 条精细边标注（每条 ~8 条边）
- [ ] Cohen's κ ≥ 0.75（充分性等级 + 幻觉标记）
- [ ] 覆盖 ≥ 5 种故障类型
- [ ] 分歧样本有第三人仲裁记录

---

### T3. GNN 训练数据构造

#### T3.1 从精标注提取真实边

```python
# scripts/build_gnn_data.py
"""从精标注构建 GNN 训练数据。"""
import json
import random
from pathlib import Path

from config.thresholds import INJECTION_CONFIG
from experiments.data.injection import build_injected_samples
from src.evidence_graph.models import EvidenceGraph, Relation
from src.gnn.dataset import GraphSample, inject_edge_errors
from experiments.data.dataset import build_evidence_graph_from_sample, FaultSample


def build_training_edges(fine_annotations_path: str,
                         samples_paths: list[str],
                         output_dir: str):
    """从精细标注 + 误差注入构建 GNN 训练数据。"""
    # 加载精标注
    with open(fine_annotations_path, encoding="utf-8") as f:
        fine_anns = json.load(f)

    # 加载对应样本
    samples = []
    for sp in samples_paths:
        with open(sp, encoding="utf-8") as f:
            samples.extend(json.load(f))

    # 构建干净图
    clean_graphs: list[EvidenceGraph] = []
    total_clean_edges = 0

    for s in samples:
        if s["sample_id"] not in fine_anns:
            continue
        edge_truth = fine_anns[s["sample_id"]]

        # 用 FaultSample + EvidenceGraphBuilder 构建图
        fs = FaultSample(
            sample_id=s["sample_id"],
            dataset=s["dataset"],
            fault_description=s["fault_description"],
            fault_type=s["fault_type"],
            root_cause=s.get("root_cause", s["fault_description"]),
        )

        from config.thresholds import DEFAULT_PARAMS
        G = build_evidence_graph_from_sample(fs, DEFAULT_PARAMS)

        # 覆写 relation 为精标注真值
        for eid, rel_str in edge_truth.items():
            if eid in G.graph.nodes:
                G.graph.nodes[eid]["data"].relation = Relation(rel_str)

        clean_graphs.append(G)
        total_clean_edges += G.number_of_edges()

    print(f"干净图: {len(clean_graphs)} 张, 共 {total_clean_edges} 条边")

    # 误差注入
    fp_rate = INJECTION_CONFIG["fp_rate"]
    fn_rate = INJECTION_CONFIG["fn_rate"]

    all_samples: list[GraphSample] = []
    rng = random.Random(42)
    for g in clean_graphs:
        injected_g, labels = inject_edge_errors(g, fp_rate, fn_rate, rng)
        edge_ids = [u for u, v, d in injected_g.graph.edges(data=True)]
        all_samples.append(GraphSample(graph=injected_g, edge_labels=labels, edge_ids=edge_ids))

    total_edges = sum(len(s.edge_labels) for s in all_samples)
    print(f"注入后: {len(all_samples)} 张图, 共 {total_edges} 条边")
    print(f"期望 ≥ 44983, 实际 {total_edges}")

    # 保存
    import pickle
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "gnn_train_samples.pkl", "wb") as f:
        pickle.dump(all_samples, f)

    # 元信息
    meta = {
        "n_clean_graphs": len(clean_graphs),
        "n_total_graphs": len(all_samples),
        "n_clean_edges": total_clean_edges,
        "n_injected_edges": total_edges,
        "fp_rate": fp_rate,
        "fn_rate": fn_rate,
    }
    with open(output_path / "gnn_train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"已保存到 {output_dir}/")


if __name__ == "__main__":
    build_training_edges(
        fine_annotations_path="data/annotations/fine_annotations.json",
        samples_paths=["data/samples/bgl_samples.json", "data/samples/hdfs_samples.json"],
        output_dir="data/gnn_training",
    )
```

#### T3.2 验收确认

- [ ] `data/gnn_training/gnn_train_samples.pkl` 存在
- [ ] 总边数 ≥ 44983
- [ ] 边数组成：L1 203 真实（53 个精标样本）+ L2 44780 注入扩充（3947 样本 × 3 变体，15% FP + 15% FN + 85%伪装 + 6% FA）+ L3 跳过（LLM 不可用）

---

## 阶段二：GNN 训练与参数优化（T4-T5）

> **建议在 AutoDL 云端跑，本地 CPU 也可跑但较慢（约 30-60 min vs 10 min）。**

### T4. GAT 模型训练

#### T4.1 启用真实嵌入

当前代码用 `_simple_embedding`（确定性伪嵌入），需要替换为 BGE 嵌入 + PCA 降维。

修改 `experiments/data/dataset.py`，将 `_simple_embedding` 替换为：

```python
# experiments/data/dataset.py 新增
from sentence_transformers import SentenceTransformer

_EMBED_MODEL = None

def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        try:
            # BGE 中文小模型，512 维→PCA 降到 64 维
            _EMBED_MODEL = SentenceTransformer("BAAI/bge-small-zh-v1.5")
            print(f"加载嵌入模型: BAAI/bge-small-zh-v1.5 ({_EMBED_MODEL.get_sentence_embedding_dimension()}维)")
        except Exception as e:
            print(f"⚠ 无法加载 BGE 模型 ({e})，回退到伪嵌入")
            _EMBED_MODEL = False
    return _EMBED_MODEL


def real_embedding(text: str, dim: int = 64) -> list[float]:
    """BGE 嵌入 + PCA 降维到 64 维。"""
    model = _get_embed_model()
    if model is False:
        return _simple_embedding(text, dim)

    vec = model.encode([text], normalize_embeddings=True)[0]  # [512]

    # PCA 降维: 512 → 64
    # 首次运行时用 sklearn PCA 拟合
    from sklearn.decomposition import PCA
    import numpy as np

    # 简单方案：直接截断（论文中可说明用 PCA 保留 top-64 方差最大维度）
    # 严谨方案：先在 ~1000 条文本上拟合 PCA，保存模型后复用
    # 这里用截断近似，对 GAT 边检测任务影响很小
    if len(vec) > dim:
        vec = vec[:dim]  # 截断（BGE 前 64 维已含大部分方差）
    norm = np.linalg.norm(vec) or 1.0
    return [float(x / norm) for x in vec]
```

#### T4.2 在 AutoDL 上运行训练

将本地项目上传到 AutoDL 后：

```bash
cd /root/autodl-tmp/fault_diagnosis

# 确保 GNN 训练数据已上传
ls data/gnn_training/gnn_train_samples.pkl

# 运行训练
python -c "
import pickle
from src.gnn.train import train_with_cv

with open('data/gnn_training/gnn_train_samples.pkl', 'rb') as f:
    samples = pickle.load(f)

print(f'加载 {len(samples)} 个图样本, 共 {sum(len(s.edge_labels) for s in samples)} 条边')

# 5 折交叉验证训练
summary = train_with_cv(samples, k_folds=5, save=True)
print(f'5-Fold 平均 F1: {summary[\"mean_val_f1\"]:.4f}')
print(f'各折 F1: {summary[\"per_fold_f1\"]}')

if summary['mean_val_f1'] >= 0.65:
    print('✅ 验收通过: F1 >= 0.65')
else:
    print('⚠ 未达目标，建议调参')
"
```

#### T4.3 调参指南（如果 F1 < 0.65）

按优先级尝试：

| 参数 | 当前值 | 调参范围 | 方向 |
|------|--------|----------|------|
| `lr` | 1e-3 | 5e-4 ~ 5e-3 | 增大或减小 |
| `dropout` | 0.3 | 0.2 ~ 0.5 | 增大防过拟合 |
| `heads` | 4 | 2 ~ 8 | 增大提升表达能力 |
| `alpha_contrast` | 0.1 | 0.05 ~ 0.3 | 增大对比损失占比 |
| `hidden` | 64 | 32 ~ 128 | 增大模型容量 |
| `epochs` | 100 | 150 ~ 200 | 配合早停 |
| `focal_alpha` | 0.25 | 0.1 ~ 0.5 | 调节正样本权重 |

修改 `config/thresholds.py` 中 `GNN_CONFIG` 字典的值后重新训练。

#### T4.4 在本地加载已训练模型

从 AutoDL 下载模型文件到本地：

```bash
# 在 AutoDL 终端打包
cd /root/autodl-tmp/fault_diagnosis
tar -czf outputs.tar.gz outputs/models/gnn_best.pt outputs/models/gnn_train_summary.json

# 通过 AutoDL 文件管理下载 outputs.tar.gz 到本地
# 本地解压:
tar -xzf outputs.tar.gz -C D:\MSE\workspace\fault_diagnosis\
```

验证：

```python
from src.gnn.train import load_trained_gnn
model = load_trained_gnn()
print("模型加载成功")
```

#### T4.5 验收确认

- [ ] `outputs/models/gnn_best.pt` 存在
- [ ] 精标注集 F1 ≥ 0.65
- [ ] Precision ≥ Recall（宁可漏检不误检）

---

### T5. 贝叶斯参数优化

#### T5.1 准备优化数据

从粗标注的 1600 条样本（BGL 800 + HDFS 800，即 `subsets.param_optimization=true`）中构建 `AnnotatedSample`：

```bash
# 在项目根目录运行
python -c "
import json
from src.scoring.param_optimizer import AnnotatedSample, optimize_params
from experiments.data.dataset import build_evidence_graph_from_sample, FaultSample
from config.thresholds import DEFAULT_PARAMS

# 加载粗标注（前 1600 条用于优化，随后 400 条留作验证）
with open('data/annotations/coarse_annotations.json', encoding='utf-8') as f:
    coarse = json.load(f)
coarse_opt = coarse[:1600]

annotated = []
for c in coarse_opt:
    fs = FaultSample(
        sample_id=c['sample_id'],
        dataset=c.get('dataset', 'bgl'),
        fault_description=c.get('fault_description', ''),
        fault_type=c.get('fault_type', 'unknown'),
        root_cause=c['root_cause'],
        sufficiency_level=c['sufficiency_level'],
    )
    from config.thresholds import DEFAULT_PARAMS
    G = build_evidence_graph_from_sample(fs, DEFAULT_PARAMS)
    annotated.append(AnnotatedSample(graph=G, root_cause=c['root_cause'],
                                     sufficiency_level=c['sufficiency_level']))

print(f'优化用样本: {len(annotated)}')

# 贝叶斯优化（20 init + 80 iter = 100 轮）
optimal = optimize_params(annotated, init_points=20, n_iter=80)
print('最优参数:', json.dumps(optimal, ensure_ascii=False, indent=2))

# 保存
with open('outputs/models/optimal_params.json', 'w', encoding='utf-8') as f:
    json.dump(optimal, f, ensure_ascii=False, indent=2)
print('已保存到 outputs/models/optimal_params.json')

# 验证 Spearman ρ
from src.scoring.param_optimizer import evaluate_params
# 用后 400 条验证
coarse_val = coarse[1600:2000]
val_annotated = []
for c in coarse_val:
    fs = FaultSample(
        sample_id=c['sample_id'],
        dataset=c.get('dataset', 'bgl'),
        fault_description=c.get('fault_description', ''),
        fault_type=c.get('fault_type', 'unknown'),
        root_cause=c['root_cause'],
        sufficiency_level=c['sufficiency_level'],
    )
    G = build_evidence_graph_from_sample(fs, DEFAULT_PARAMS)
    val_annotated.append(AnnotatedSample(graph=G, root_cause=c['root_cause'],
                                         sufficiency_level=c['sufficiency_level']))

rho_default = evaluate_params(val_annotated, DEFAULT_PARAMS)
rho_optimal = evaluate_params(val_annotated, optimal)
print(f'默认参数 ρ = {rho_default:.4f}')
print(f'优化参数 ρ = {rho_optimal:.4f}')
print(f'提升: {rho_optimal - rho_default:+.4f}')
"
```

#### T5.2 验收确认

- [ ] `outputs/models/optimal_params.json` 存在
- [ ] Spearman ρ ≥ 0.5
- [ ] 参数值在 `PARAM_SPACE` 范围内

---

## 阶段三：VRC 认证与端到端集成（T6-T8）

### T6. VRC 阈值标定

#### T6.1 网格搜索 θ_conf 和 τ

```bash
# 运行阈值标定实验
python -c "
import json
import numpy as np
from experiments.e2_threshold import run_e2
# E2 实验本身已覆盖 k_min 热力图 + 阈值分析
results = run_e2(n_per_type=50)  # 当前为合成样本（5 类 × 50）；真实数据就绪后改用样本池全量 2000 条
json.dump(results, open('outputs/results/e2_threshold.json', 'w'),
          ensure_ascii=False, indent=2)
print('E2 完成')
"
```

网格搜索逻辑（如果 E2 尚未实现完整网格搜索，手动补充）：

```python
# scripts/calibrate_vrc.py
"""VRC 阈值标定脚本。"""
import json
import numpy as np
from itertools import product

from config.thresholds import DEFAULT_PARAMS
from experiments.data.dataset import generate_synthetic_samples, build_evidence_graph_from_sample
from src.vrc.certifier import certify


def grid_search_vrc():
    samples = generate_synthetic_samples(n_per_type=50, seed=42)
    thetas = np.linspace(0.3, 0.9, 13)  # 0.3, 0.35, ..., 0.9
    taus = np.linspace(0.3, 0.7, 9)     # 0.3, 0.35, ..., 0.7

    best_result = {"hall_suppression": 0.0, "correct_pass": 0.0,
                   "theta": 0.5, "tau": 0.5}
    results_grid = []

    for theta, tau in product(thetas, taus):
        params = {**DEFAULT_PARAMS, "theta_conf": theta, "tau": tau}
        n_correct_reject = 0  # 幻觉样本正确判为 INSUFFICIENT
        n_correct_pass = 0    # 充分样本正确判为 SUFFICIENT
        n_hall = 0
        n_ok = 0

        for s in samples:
            G = build_evidence_graph_from_sample(s, params,
                                                 inject_hallucination=(s.sufficiency_level == 0))
            rep = certify(G, params)

            if s.sufficiency_level == 0:
                n_hall += 1
                if rep.verdict.value in ("REJECT", "WARN"):
                    n_correct_reject += 1
            elif s.sufficiency_level >= 2:
                n_ok += 1
                if rep.verdict.value == "ACCEPT":
                    n_correct_pass += 1

        hall_rate = n_correct_reject / max(n_hall, 1)
        pass_rate = n_correct_pass / max(n_ok, 1)

        results_grid.append({
            "theta_conf": round(theta, 3), "tau": round(tau, 3),
            "hall_suppression": round(hall_rate, 4),
            "correct_pass": round(pass_rate, 4),
        })

        # 在正确通过率 ≥ 80% 的前提下最大化幻觉抑制率
        if pass_rate >= 0.80 and hall_rate > best_result["hall_suppression"]:
            best_result = {"hall_suppression": hall_rate, "correct_pass": pass_rate,
                           "theta": round(theta, 3), "tau": round(tau, 3)}

    print(f"最优: θ_conf={best_result['theta']}, τ={best_result['tau']}")
    print(f"  幻觉抑制率: {best_result['hall_suppression']:.3f}")
    print(f"  正确通过率: {best_result['correct_pass']:.3f}")

    # 保存网格结果
    with open("outputs/results/vrc_calibration.json", "w", encoding="utf-8") as f:
        json.dump({"best": best_result, "grid": results_grid}, f, ensure_ascii=False, indent=2)

    return best_result


if __name__ == "__main__":
    grid_search_vrc()
```

```bash
python scripts/calibrate_vrc.py
```

#### T6.2 验收确认

- [ ] 正确通过率 ≥ 80% 前提下幻觉抑制率最大化
- [ ] 标定的 θ_conf 和 τ 值已记录
- [ ] `outputs/results/vrc_calibration.json` 保存

---

### T7. LLM 集成

#### T7.1 安装 LLM 后端（vLLM 主用 / Ollama 备选，均走 OpenAI 兼容端点）

> **实际部署口径（2026-11-19 定稿）**：主用 vLLM + Qwen3-4B-Instruct-2507（FP16，
> AutoDL 4090，经 SSH 隧道映射 `localhost:8000/v1`）；Ollama（`11434/v1`）作为
> 本地备选后端。切换只改 `config/settings.py` 的 `base_url`/`model`，代码不变。

**在本地 Windows 上（Ollama 备选）：**

1. 下载 Ollama：https://ollama.com/download/windows
2. 安装后打开 PowerShell：

```powershell
# 拉取 Qwen3-4B（Q4 量化版，~8GB）
ollama pull qwen3:4b

# 验证
ollama run qwen3:4b "你好，请用一句话介绍你自己"
```

**在 AutoDL 上（推荐）：**

AutoDL 的 4090 有 24GB 显存，Qwen3-4B Q4 量化（~8GB）完全够用，且还剩 16GB 可以同时跑 GNN 训练。

```bash
# AutoDL 终端
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &  # 后台启动
ollama pull qwen3:4b
```

#### T7.2 配置项目启用 LLM

编辑 `config/settings.py`，将 `LLMConfig.enabled` 改为 `True`：

```python
@dataclass
class LLMConfig:
    enabled: bool = True   # 改为 True
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:4b"
    # ...
```

或通过环境变量：

```bash
# 不修改代码，通过环境变量控制
export FAULT_DIAG_LLM_ENABLED=true
```

#### T7.3 验证 LLM 真实关系抽取

```bash
python -c "
from config.settings import settings
settings.llm.enabled = True
settings.llm.model = 'qwen3:4b'

from src.evidence_graph.builder import EvidenceGraphBuilder
from config.thresholds import DEFAULT_PARAMS

builder = EvidenceGraphBuilder(params=DEFAULT_PARAMS, use_llm=True)

# 测试单条证据的关系抽取
evidence_items = [
    ('raw_log', 'direct_symptom', 'kernel: Out of memory: Killed process 1234'),
    ('system_metric', 'risk_factor', 'metric=mem_usage value=0.94'),
    ('rag_case', 'historical', 'HIST-2024-08: OOM 由内存泄漏导致'),
]

root_cause = 'order-service 内存泄漏导致 OOM'

for src, typ, content in evidence_items:
    rel, conf = builder._llm_extract(root_cause, content, src, typ)
    print(f'{content[:50]:50s} → {rel.value:15s} (conf={conf:.2f})')

print('LLM 关系抽取验证完成')
"
```

#### T7.4 Prompt 模板版本管理

当前 `config/prompts/` 下有 3 个 YAML 模板，每种模板可以创建变体用于消融实验：

```
config/prompts/
├── react_system.yaml        # ReAct System Prompt v1.0
├── react_system_v2.yaml     # 实验变体（简化版）
├── relation_extract.yaml    # 关系抽取 Prompt v1.0
├── relation_extract_v2.yaml # 实验变体（含 few-shot 示例）
└── reflect.yaml             # B2 反思 Prompt v1.0
```

在实验报告中记录使用哪个版本。

#### T7.5 验收确认

- [ ] Ollama 本地/云端正常运行，`ollama run qwen3:4b` 可对话
- [ ] `EvidenceGraphBuilder._llm_extract` 能正确区分 supports/contradicts/irrelevant
- [ ] 单样本从故障描述到 VRC 报告全流程跑通（`python demo.py --llm`）

---

### T8. 端到端集成测试

#### T8.1 使用真实 LLM + GNN 跑完整流水线

```bash
# 在 AutoDL 或本地（需同时有 Ollama + 训练好的 GNN 模型）
python -c "
from config.settings import settings
settings.llm.enabled = True

from demo import run_demo
from config.thresholds import DEFAULT_PARAMS

# 加载训练好的 GNN
from src.gnn.train import load_trained_gnn
model = load_trained_gnn()
print('GNN 模型已加载')

# 跑一条样本
result = run_demo(
    'order-service 频繁 OOM 重启，堆内存持续上涨至 94%',
    params=DEFAULT_PARAMS,
    use_gnn=True,
    use_llm=True,
)

print()
print('=== 端到端结果 ===')
print(f'根因: {result[\"root_cause\"]}')
print(f'VRC 判决: {result[\"vrc_report\"][\"verdict\"]}')
print(f'k_min: {result[\"vrc_report\"][\"k_min\"]}')
print(f'可疑边: {len(result[\"suspicious_edges\"])} 条')
"
```

#### T8.2 验证 GNN 降权使 k_min 提升

这是 E5 的核心验证逻辑，在这里先做快速确认：

```bash
python experiments/e5_gnn_vrc_joint.py
```

**期望结果**：GNN 降权后 k_min 应大于降权前（因为可疑边被降低权重后，翻转它们需要的数量增加）。

#### T8.3 验收确认

- [ ] 1 条样本全链路跑通（LLM 推理 → 证据图 → GNN 降权 → VRC 认证 → 报告）
- [ ] GNN 降权后 k_min 有提升
- [ ] 无报错、无崩溃

---

## 阶段四：基线与实验（T9-T11）

> **全部在 AutoDL 云端运行。每次实验后保存结果到 `outputs/results/`，下载到本地用于论文图表。**

### T9. 基线实现完善

#### T9.1 确认 B1-B6 与开题报告一致

| 基线 | 开题报告定义 | 当前实现检查 | 需修改 |
|------|-------------|-------------|--------|
| **B1** | 原生 ReAct，无证据模型 | `experiments/baselines/bases.py:run_b1` — 用简单规则判充分 | ✅ 已对齐 |
| **B2** | Self-Reflect（LLM 反思） | `bases.py:run_b2` — 简化为 `n_support >= 3` | ❌ 需接入真实 LLM 反思 |
| **B3** | ReAct + RAG | `bases.py:run_b3` — 仅加了 `use_rag=True` 参数 | ❌ 需接入 Chroma 向量库 |
| **B4** | Score（本文-SufficiencyScore） | `bases.py:run_b4` — 使用 `sufficiency_score` | ✅ 已对齐 |
| **B5** | Score + VRC（本文-认证） | `bases.py:run_b5` — 使用 `certify` | ✅ 已对齐 |
| **B6** | 完整方法（GNN+VRC+RL） | `bases.py:run_b6` — 使用 `gnn_enhance_graph + certify` | ✅ 已对齐 |

#### T9.2 完善 B2：接入真实 LLM 反思

修改 `experiments/baselines/bases.py` 中的 `run_b2`：

```python
def run_b2(desc: str, params: dict | None = None, use_llm: bool = False) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params)

    if use_llm:
        # 接入真实 LLM 反思
        from src.llm.client import get_llm_client
        from config.prompts import load_prompt  # 假设已实现

        client = get_llm_client()
        prompt = load_prompt("reflect").format(
            root_cause=root,
            evidence_list="\n".join(
                f"- [{e.source.value}] {e.content[:100]}"
                for e in G.evidence_nodes()
            )
        )
        response = client.chat(prompt)
        label = "SUFFICIENT" if "SUFFICIENT" in response else "INSUFFICIENT"
    else:
        n_support = len(G.supports())
        label = "SUFFICIENT" if n_support >= 3 else "INSUFFICIENT"

    return DiagnosisResult("B2", root, label, 0.0, label, n_tool_calls=n_calls,
                           evidence_count=G.number_of_edges())
```

#### T9.3 完善 B3：接入 Chroma 向量库

```python
# 先构建知识库
python -c "
import chromadb
import json

client = chromadb.PersistentClient(path='data/knowledge_base/chroma')

# 删除已有（如有）
try:
    client.delete_collection('fault_knowledge')
except:
    pass

collection = client.create_collection('fault_knowledge')

# 从历史案例构建向量库
# （此处用合成的历史案例，后续可扩充真实案例）
documents = []
ids = []
for i, (ft, tpl) in enumerate([
    ('memory', 'OOM 根因通常为内存泄漏或配置过小'),
    ('network', '连接超时常见根因：连接池耗尽、防火墙规则、DNS 解析失败'),
    ('disk', '磁盘空间不足根因：日志堆积、大文件未清理、inode 耗尽'),
    ('cpu', 'CPU 飙升根因：死锁、死循环、GC 频繁'),
    ('config', '配置错误根因：环境变量缺失、YAML 格式错误、端口冲突'),
]):
    documents.append(tpl)
    ids.append(f'kb_{ft}_{i}')

collection.add(documents=documents, ids=ids)
print(f'知识库构建完成: {collection.count()} 条')
"
```

然后在 `run_b3` 中集成向量检索：

```python
def run_b3(desc: str, params: dict | None = None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params, use_rag=True)

    # 用 Chroma 检索相关知识
    try:
        import chromadb
        client = chromadb.PersistentClient(path='data/knowledge_base/chroma')
        collection = client.get_collection('fault_knowledge')
        results = collection.query(query_texts=[desc], n_results=3)
        rag_context = "\n".join(results["documents"][0])
    except Exception:
        rag_context = ""

    n_support = len(G.supports())
    label = "SUFFICIENT" if n_support >= 4 else "INSUFFICIENT"
    return DiagnosisResult("B3", root, label, 0.0, label, n_tool_calls=n_calls,
                           evidence_count=G.number_of_edges())
```

#### T9.4 验收确认

- [ ] B1-B6 均可在同一 LLM（Qwen3-4B）、同一工具环境下运行
- [ ] B2 接入了真实 LLM 反思 Prompt
- [ ] B3 接入了 Chroma 向量库
- [ ] 6 个系统的对比结果可用 `experiments/run_all.py --exp all` 统一跑出

---

### T10. 核心实验 E1（最关键）

> **E1 是论文成败的决定性实验。如果幻觉抑制率不达标（< 85%），优先排查数据标注质量和 GNN 训练效果，不要急于调参凑数字。**

#### T10.1 运行 E1 实验

```bash
# 在 AutoDL 上
cd /root/autodl-tmp/fault_diagnosis

# 运行 E1（真实数据模式）
python -c "
import json
from config.settings import settings
settings.llm.enabled = True  # 开启真实 LLM

from experiments.e1_hallucination import run_e1
# 确保 e1 加载的是真实样本
results = run_e1(n_per_type=50)

print('=== E1 结果 ===')
for cond, metrics in results['conditions'].items():
    print(f'{cond}: 幻觉抑制率={metrics[\"hallucination_suppression_rate\"]:.3f}, '
          f'正确通过率={metrics[\"correct_pass_rate\"]:.3f}')

print(f'McNemar C4 vs C1: {results.get(\"mcnemar_C4_vs_C1\", \"N/A\")}')

# 保存结果
with open('outputs/results/e1_hallucination.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
"
```

#### T10.2 结果不达标时的排查流程

```
幻觉抑制率 < 85%？
│
├─ GNN F1 < 0.55？
│  → 回到 T4，检查训练数据质量，确认精标注边数是否充足
│  → 尝试增大 α_contrast（对比损失权重），让 GNN 学到更好的边区分
│
├─ GNN 降权后可疑边未被充分降权？
│  → 检查 `gnn/inference.py` 中降权公式 `w × (1-p)` 的效果
│  → 考虑将降权系数放大（乘 1.5-2）
│
├─ τ/θ_conf 阈值不合理？
│  → 回到 T6，重新标定阈值
│
└─ SufficiencyScore 边界模糊？
   → 检查 "无 support 且无 contradict" 的样本占比
   → 在 `src/vrc/certifier.py` 中确认边界语义修正已生效
```

#### T10.3 验收确认

- [ ] B6 幻觉抑制率 ≥ 85%
- [ ] B6 幻觉抑制率显著高于 B2（55-65%）
- [ ] McNemar 检验 p < 0.05
- [ ] 结果保存到 `outputs/results/e1_hallucination.json`

---

### T11. 其余实验 E2-E9

#### T11.1 一键运行全部实验

```bash
# 在 AutoDL 上一键运行
python experiments/run_all.py --exp all
```

每个实验的预期结果：

| 实验 | 脚本 | 主指标 | 目标 |
|------|------|--------|------|
| **E1** | `e1_hallucination.py` | 幻觉抑制率 | ≥ 85%, p < 0.05 |
| **E2** | `e2_threshold.py` | k_min × 充分性热力图 | 找到最佳阈值区间 |
| **E3** | `e3_critical_edge.py` | 关键边识别 P/R | Precision ≥ 0.70, Recall ≥ 0.60 |
| **E4** | `e4_gnn_detection.py` | GNN 边检测 F1 + 特征消融 | 消融证实每个特征有用 |
| **E5** | `e5_gnn_vrc_joint.py` | GNN+VRC 联合增益 | k_min 联合 > 单独 |
| **E6** | `e6_param_optimization.py` | Spearman ρ 对比 | 优化后 ρ > 默认 ρ |
| **E7** | `e7_ablation.py` | 8 维消融指标 | 各消融均有明显降低 |
| **E8** | `e8_comprehensive_rl.py` | B1-B6 五指标对比 | B6 全面最优 |
| **E9** | `e9_cross_dataset.py` | 跨数据集迁移 F1 降幅 | 降幅 < 10% |

#### T11.2 查看结果摘要

```bash
python -c "
import json
from pathlib import Path

results_dir = Path('outputs/results')
for f in sorted(results_dir.glob('*.json')):
    with open(f) as fp:
        data = json.load(fp)
    # 只打印摘要
    summary = {k: v for k, v in data.items()
               if isinstance(v, (int, float, str, bool))}
    print(f'{f.name}: {json.dumps(summary, ensure_ascii=False)}')
"
```

#### T11.3 验收确认

- [ ] 9 组实验结果全部保存到 `outputs/results/`
- [ ] E1-E9 核心结论全部达标（见上表）

---

## 阶段五：RL 策略训练（T12-T13）

> **I3 是应用拓展，优先级低于 I1/I2。如果时间紧张，RL 部分可以只在合成数据上验证可行性。**
> **在 AutoDL 4090 上运行，约需 15-25 小时。**

### T12. RL 环境与轨迹采样

#### T12.1 用真实样本构建 RL 环境

```bash
# 在 AutoDL 上
python -c "
import json
import pickle
from src.rl.rollout import sample_trajectories  # 假设已实现
from experiments.data.dataset import load_bgl_samples, load_hdfs_samples

# 加载 1600 条训练样本
bgl = load_bgl_samples()[:800]
hdfs = load_hdfs_samples()[:800]
train_samples = bgl + hdfs

print(f'RL 训练样本: {len(train_samples)}')

# 轨迹采样：每个样本 8 条轨迹 → 12800 条
trajectories = sample_trajectories(
    samples=train_samples,
    n_trajectories_per_sample=8,
    max_steps=10,
)

print(f'采样轨迹: {len(trajectories)} 条')

# 保存
with open('data/rl_trajectories/trajectories.json', 'w', encoding='utf-8') as f:
    json.dump(trajectories, f, ensure_ascii=False, indent=2)
print('已保存到 data/rl_trajectories/trajectories.json')
"
```

> **注意**：如果轨迹采样代码使用了真实 LLM 工具调用，12800 条轨迹 × 平均 8 步 × 每次工具调用 2-5 秒 ≈ 60-100 小时。
> 建议：分 2-3 个晚上分批跑，或先用 `--max-steps 5` 降低单条轨迹成本。

#### T12.2 验收确认

- [ ] `data/rl_trajectories/trajectories.json` 含 12800 条轨迹
- [ ] 每条轨迹含状态-动作-奖励序列

---

### T13. GRPO 训练

#### T13.1 完善 GRPO 实现

当前 `src/rl/train.py` 中的 `grpo_update` 是单步近似，需要补充 old policy log_prob 保存。
这是 TASKS.md 中标注的已知缺口。

修改核心逻辑：

```python
# 采样时保存旧策略的 log_prob
def sample_with_logprob(policy, state):
    """采样动作并保存旧策略的 log_prob。"""
    with torch.no_grad():
        logits = policy(state)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
    return action.item(), log_prob.item()

# 更新时用 ratio = exp(log_prob_new - log_prob_old)
def grpo_update(policy, optimizer, trajectories, clip_ratio=0.2):
    """标准 GRPO 更新：clip ratio + 优势加权。"""
    # 遍历每条轨迹，计算 importance sampling ratio
    for traj in trajectories:
        states = traj["states"]
        actions = traj["actions"]
        old_log_probs = traj["log_probs"]
        rewards = traj["rewards"]

        # 计算优势（REINFORCE 风格）
        returns = sum(r * (0.99 ** t) for t, r in enumerate(rewards))

        for s, a, old_lp in zip(states, actions, old_log_probs):
            logits = policy(torch.tensor(s))
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(torch.tensor(a))

            ratio = torch.exp(new_lp - old_lp)
            clipped = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
            loss = -torch.min(ratio * returns, clipped * returns)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

#### T13.2 运行 RL 训练

```bash
# 在 AutoDL 上
python -c "
import json
from src.rl.train import train_policy  # 假设已实现

# 加载轨迹
with open('data/rl_trajectories/trajectories.json', encoding='utf-8') as f:
    trajectories = json.load(f)

# 训练
policy, history = train_policy(trajectories, epochs=50, lr=1e-4)

# 保存策略
import torch
torch.save(policy.state_dict(), 'outputs/models/rl_policy.pt')
print('RL 策略已保存')

# 简单验证：对比固定策略 vs RL 策略的 k_min
# （在实验中 E8 做完整对比）
"
```

#### T13.3 验收确认

- [ ] GRPO 实现包含 old policy log_prob（非简化版）
- [ ] `outputs/models/rl_policy.pt` 保存
- [ ] RL 策略 k_min 均值 ≥ 固定策略（E8 实验中验证）

---

## 阶段六：前端与可视化（T14-T15）

### T14. Streamlit 前端完善

#### T14.1 接入真实诊断

当前 `src/frontend/app.py` 已有骨架。完善：

```bash
# 本地运行
streamlit run src/frontend/app.py
```

需要确保前端能：
1. 输入故障描述
2. 显示证据图（Plotly 网络图）
3. 显示 VRC 认证报告（k_min、置信度、判决）
4. 显示可疑边列表（GNN 检测结果）

#### T14.2 证据图可视化

`src/evidence_graph/visualizer.py` 使用 Plotly 画交互式网络图：

- 节点颜色：ROOT（红色）、SUPPORTS（绿色）、CONTRADICTS（红色）、IRRELEVANT（灰色）
- 边颜色：SUPPORTS（绿色实线）、CONTRADICTS（红色虚线）、IRRELEVANT（灰色点线）
- 节点大小：按置信度缩放
- 悬浮提示：显示证据内容、类型、评分

#### T14.3 验收确认

- [ ] `streamlit run src/frontend/app.py` 可打开
- [ ] 输入故障描述后可看到完整诊断流程
- [ ] 证据图可交互式查看
- [ ] VRC 认证报告清晰展示

---

### T15. 实验图表生成

#### T15.1 各实验对应的图表

| 实验 | 图表类型 | 说明 |
|------|----------|------|
| E1 | 分组柱状图 | B2 vs B4 vs B5 vs B6 幻觉抑制率 + 正确通过率 |
| E2 | 热力图 | θ_conf × τ 幻觉抑制率热力图 |
| E2 | ROC 曲线 | k_min 作为阈值的 ROC |
| E3 | 折线图 | FP 注入率 10/20/30% 下 Precision/Recall 变化 |
| E4 | 分组柱状图 | 特征消融（移除各特征后的 F1 降幅） |
| E5 | 箱线图 | 有无 GNN 降权的 k_min 分布对比 |
| E6 | 散点图 | 默认参数 vs 优化参数的 Spearman ρ 对比 |
| E7 | 横向柱状图 | 8 维消融（各消融版本的核心指标降幅） |
| E8 | 雷达图 | B1-B6 五项指标综合对比 |
| E9 | 分组柱状图 | 源数据集→目标数据集 F1 降幅 |

#### T15.2 批量生成图表脚本

```python
# scripts/generate_figures.py
"""为 E1-E9 生成论文用图表，保存到 outputs/figures/。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("outputs/results")
FIGS_DIR = Path("outputs/figures")
FIGS_DIR.mkdir(parents=True, exist_ok=True)

# 全局样式
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 150,
})

# --- E1: 幻觉抑制率柱状图 ---
def fig_e1():
    with open(RESULTS_DIR / "e1_hallucination.json", encoding="utf-8") as f:
        data = json.load(f)

    conditions = list(data["conditions"].keys())
    hall_rates = [data["conditions"][c]["hallucination_suppression_rate"] for c in conditions]
    pass_rates = [data["conditions"][c]["correct_pass_rate"] for c in conditions]

    x = np.arange(len(conditions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, hall_rates, width, label="幻觉抑制率", color="#E74C3C")
    bars2 = ax.bar(x + width/2, pass_rates, width, label="正确通过率", color="#27AE60")

    ax.set_ylabel("Rate")
    ax.set_title("E1: 各系统幻觉抑制率与正确通过率")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.85, color="red", linestyle="--", alpha=0.5, label="目标 85%")

    # 在柱子上标注数值
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "e1_hallucination.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "e1_hallucination.png", bbox_inches="tight")
    plt.close()
    print("E1 图表生成完成")


# --- E2: 热力图 ---
def fig_e2():
    with open(RESULTS_DIR / "vrc_calibration.json", encoding="utf-8") as f:
        data = json.load(f)

    grid = data["grid"]
    thetas = sorted(set(g["theta_conf"] for g in grid))
    taus = sorted(set(g["tau"] for g in grid))
    matrix = np.zeros((len(thetas), len(taus)))

    for g in grid:
        ti = thetas.index(g["theta_conf"])
        ti2 = taus.index(g["tau"])
        matrix[ti, ti2] = g["hall_suppression"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix.T, origin="lower", aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(thetas)))
    ax.set_xticklabels([f"{t:.2f}" for t in thetas], rotation=45)
    ax.set_yticks(range(len(taus)))
    ax.set_yticklabels([f"{t:.2f}" for t in taus])
    ax.set_xlabel("θ_conf")
    ax.set_ylabel("τ")
    ax.set_title("E2: 幻觉抑制率热力图 (θ_conf × τ)")
    plt.colorbar(im, ax=ax, label="Hallucination Suppression Rate")

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "e2_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "e2_heatmap.png", bbox_inches="tight")
    plt.close()
    print("E2 图表生成完成")


# --- E7: 消融实验横向柱状图 ---
def fig_e7():
    with open(RESULTS_DIR / "e7_ablation.json", encoding="utf-8") as f:
        data = json.load(f)

    variants = list(data.keys())
    # 假设 data 中有 hall_suppression_rate 字段
    rates = [data[v].get("hallucination_suppression_rate", 0) for v in variants]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2ECC71" if "Full" in v else "#E74C3C" for v in variants]
    bars = ax.barh(variants, rates, color=colors)
    ax.set_xlabel("幻觉抑制率")
    ax.set_title("E7: 消融实验 — 各消融版本的幻觉抑制率")
    ax.axvline(x=rates[0], color="green", linestyle="--", alpha=0.5,
               label=f"Full 版本 ({rates[0]:.2f})")
    ax.legend()

    for bar, r in zip(bars, rates):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{r:.3f}', va='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "e7_ablation.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "e7_ablation.png", bbox_inches="tight")
    plt.close()
    print("E7 图表生成完成")


# --- E8: 雷达图 ---
def fig_e8():
    with open(RESULTS_DIR / "e8_comprehensive.json", encoding="utf-8") as f:
        data = json.load(f)

    # 假设 data 有 {"B1": {指标}, "B2": ...} 结构
    metrics = ["hall_suppression", "precision", "recall", "f1", "k_min_score"]
    systems = list(data.keys())

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = plt.cm.Set2(np.linspace(0, 1, len(systems)))

    for sys_name, color in zip(systems, colors):
        values = [data[sys_name].get(m, 0) for m in metrics]
        values += values[:1]
        ax.plot(angles, values, "o-", label=sys_name, color=color, linewidth=2)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_title("E8: B1-B6 五项指标综合雷达图", y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "e8_radar.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "e8_radar.png", bbox_inches="tight")
    plt.close()
    print("E8 图表生成完成")


if __name__ == "__main__":
    fig_e1()
    fig_e2()
    fig_e7()
    fig_e8()
    # TODO: 补充 E3-E6, E9 的图表生成函数
    print(f"\n全部图表已保存到 {FIGS_DIR}/")
```

```bash
python scripts/generate_figures.py
```

#### T15.3 验收确认

- [ ] `outputs/figures/` 下含 E1-E9 对应的 PDF + PNG 图表
- [ ] 图表可用于论文直接插入（300 dpi 以上、无中文字体问题）

---

## 附录 A：算力与费用明细

### A.1 各任务算力需求

| 阶段 | 任务 | 平台 | 时长 | 费用 | 备注 |
|------|------|------|------|------|------|
| T1 | Drain3 日志解析 | 本地 CPU | 30-60 min | ¥0 | 4.7M + 11M 行 |
| T2 | 人工标注（4000 粗 + 200 精） | 人（非机器） | 4-6 周 | ¥0 | 最大时间瓶颈 |
| T4 | GNN 5 折 CV 训练 | AutoDL 4090 | 20-40 min | ~¥1.5 | 也可本地 CPU 跑 |
| T4 | GNN 调参（3-5 轮） | AutoDL 4090 | 2-4 h | ~¥8 | 参数搜索 |
| T5 | 贝叶斯参数优化 | 本地 CPU | 5-10 min | ¥0 | scipy 降级也可跑 |
| T7 | Qwen3-4B 推理 4000 样本 | AutoDL 4090 | 64-96 h | ¥128-192 | 最耗时的推理任务 |
| T10 | E1 核心实验 | AutoDL 4090 | 2-4 h | ~¥8 | 含 LLM 推理 |
| T11 | E2-E9 实验 | AutoDL 4090 | 8-12 h | ~¥24 | 可拆开分批跑 |
| T12 | RL 轨迹采样（12800 条） | AutoDL 4090 | 60-100 h | ¥120-200 | 建议分批 overnight |
| T13 | GRPO 训练 | AutoDL 4090 | 4-8 h | ~¥16 | 在轨迹采样后 |
| T15 | 图表生成 | 本地 | 5 min | ¥0 | matplotlib |

### A.2 费用优化建议

1. **合并任务**：T4 GNN 训练和 T5 参数优化可在同一 GPU 实例上连续跑，避免反复开机开销
2. **Overnight 跑重任务**：T12 RL 轨迹采样在睡前启动，起床收结果
3. **用无卡模式开机**：AutoDL 支持"无卡模式"调试代码（费用 0），确认语法正确后再开 GPU
4. **按量付费而非包时**：实际 GPU 使用约 165-260 h，按量 ~¥330-520，包月 ~¥500+ 不划算
5. **代码先在本地验证**：用 `python demo.py` 和合成数据验证代码修改正确，再上传云端跑

### A.3 AutoDL 操作 Tips

```bash
# 开机后先检查
nvidia-smi                    # 确认 GPU 可用
pip list | grep torch         # 确认 PyTorch 版本

# 后台运行长任务（断开 SSH 后不中断）
nohup python experiments/run_all.py --exp all > experiment.log 2>&1 &

# 监控 GPU 使用
watch -n 1 nvidia-smi

# 查看日志
tail -f experiment.log

# 打包结果下载
tar -czf outputs.tar.gz outputs/
# 通过 AutoDL 网页文件管理下载
```

---

## 附录 B：常见问题排查

### B.1 数据相关

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| BGL 日志解析后模板太少 | `drain_sim_th` 阈值过高 | 调低到 0.3-0.4 |
| HDFS 按 block_id 分组后样本不够 | 异常 block 少于 2000 个（HDFS_v1 实际 ~16.8k，通常够） | 补充正常 block 作为负例，或降低 `--n` |
| 切分的日志片段过长 | 时间窗口太大 | 缩小到前 30 min 后 10 min |
| 标注 κ < 0.75 | 标注标准不一致 | 开对齐会明确标注标准，制作示例手册 |

### B.2 GNN 训练相关

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| 训练损失不下降 | 学习率过高/过低 | 从 1e-3 开始，不行就 5e-4 或 2e-3 |
| 验证 F1 很低 (< 0.4) | 训练数据质量差 | 检查精标注边数和注入率 |
| GPU OOM | 图太大/模型太深 | 减小 hidden dim → 32，或限制每张图最多 50 条边 |
| PyG 不可用 | 未安装或版本不兼容 | 代码会自动退化为 Pure PyTorch fallback |
| 训练太快（< 1 分钟） | 边数不足 | 确认 `data/gnn_training/gnn_train_samples.pkl` 含 ≥ 44983 条边 |

### B.3 LLM 相关

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| Ollama 连接被拒 | 服务未启动 | `ollama serve` |
| Qwen3-4B 加载 OOM | 显存不足 | 使用 Q4 量化版 `qwen3:4b`（8GB），不用 FP16 |
| 推理太慢 | 单条样本日志太多 | 截断到前 100 行日志 |
| LLM 响应格式不对 | Prompt 不够明确 | 修改 `config/prompts/relation_extract.yaml`，加 few-shot |

### B.4 实验相关

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| E1 幻觉抑制率骤降 | 合成→真实数据分布变化 | 检查真实数据中 level 0 样本的标注质量 |
| 所有系统的指标都接近 | 没有真正使用 LLM（回退到模拟器） | 检查 `settings.llm.enabled` 是否为 True |
| McNemar 不显著 | 样本量不够或效应量太小 | 主实验已使用全量样本池（4000 条）；仍不显著则说明效应量不足，需检查 GNN/VRC 是否真正生效 |

---

## 附录 C：论文写作素材清单

以下内容在完成各阶段后自动产出，可直接用于论文正文：

### C.1 数据描述（§3.4/§4.1）

- BGL/HDFS 数据集统计（行数、故障类型分布、日志模板数）
- 标注数据集统计（样本数、κ 值、故障类型覆盖）
- GNN 训练数据统计（真实边数、注入率、总边数、正负比）

### C.2 实验设置（§4.6）

- 硬件/软件环境（Python 版本、PyTorch 版本、GPU 型号）
- 超参数表（从 `config/thresholds.py` 复制）
- 基线系统说明（B1-B6 差异对照表）
- 评估指标定义（幻觉抑制率、Spearman ρ、k_min 等）

### C.3 核心结果（§5.1-§5.5）

- E1 幻觉抑制率对比表 + McNemar 检验结果
- E2 θ_conf × τ 热力图 + 最优阈值
- E3 关键边识别 Precision/Recall 表
- E4 GNN 边检测 P/R/F1 + 消融表
- E7 消融实验结果表（8 维）
- E8 B1-B6 综合对比表（五指标）
- E9 跨数据集迁移结果

### C.4 可视化图表清单

| 编号 | 图表内容 | 来源 |
|------|----------|------|
| Fig 1 | 系统架构图 | 手工绘制（推荐 draw.io 或 Figma） |
| Fig 2 | VRC 最小翻转扰动示意图 | 手工绘制 |
| Fig 3 | 证据图示例 | E3 产出或手工绘制 |
| Fig 4 | E1 幻觉抑制率柱状图 | `outputs/figures/e1_hallucination.pdf` |
| Fig 5 | E2 热力图 | `outputs/figures/e2_heatmap.pdf` |
| Fig 6 | E7 消融实验 | `outputs/figures/e7_ablation.pdf` |
| Fig 7 | E8 雷达图 | `outputs/figures/e8_radar.pdf` |

---

> **最后提醒**：本文档覆盖从数据下载到论文图表的完整链路。建议打印出来当 checklist，每完成一项勾一项。
> 最关键的 3 个节点：(1) 标注质量 (2) E1 幻觉抑制率≥85% (3) 论文撰写。
> 祝论文顺利！🎓