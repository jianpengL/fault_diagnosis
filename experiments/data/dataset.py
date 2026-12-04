"""数据集加载与预处理：BGL/HDFS + 合成样本。

真实数据集从 LogHub (data/loghub/) 读取结构化 CSV，构建 FaultSample。
在缺少真实数据时仍可用合成生成器跑通全部实验流程（demo 模式）。
"""
from __future__ import annotations

import csv
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType, Relation,
    ROOT_NODE_ID, cosine_sim,
)
from src.scoring.factors import score_evidence


@dataclass
class FaultSample:
    """一条故障样本（含 ground truth）。"""
    sample_id: str
    dataset: str               # bgl / hdfs / synthetic
    fault_description: str
    fault_type: str
    root_cause: str
    root_cause_correct: bool = True
    sufficiency_level: int = 3   # 0..3
    is_hallucination: bool = False
    evidence_specs: list[dict] = field(default_factory=list)  # 证据生成规格

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id, "dataset": self.dataset,
            "fault_description": self.fault_description, "fault_type": self.fault_type,
            "root_cause": self.root_cause, "root_cause_correct": self.root_cause_correct,
            "sufficiency_level": self.sufficiency_level,
            "is_hallucination": self.is_hallucination,
            "evidence_specs": self.evidence_specs,
        }


# ---------- 合成样本生成 ----------
_SYNTH_TEMPLATES = {
    "memory": {
        "desc": "order-service 频繁 OOM 重启，堆内存持续上涨至 94%",
        "root": "order-service 内存泄漏导致 OOM（PreparedStatement 累积未释放）",
        "evidence": [
            ("原始日志", "直接症状", "kernel: Out of memory: Killed process 1234 (java)", Relation.SUPPORTS, 0.9),
            ("系统指标", "致病因素", "metric=mem_usage value=0.94", Relation.SUPPORTS, 0.85),
            ("原始日志", "致病因素", "java: ERROR GC overhead limit exceeded", Relation.SUPPORTS, 0.8),
            ("RAG案例", "历史先例", "HIST-2024-08: OOM 由内存泄漏导致", Relation.SUPPORTS, 0.6),
            ("工具输出", "上下文信息", "知识库：OOM 常见根因包括内存泄漏", Relation.IRRELEVANT, 0.4),
        ],
    },
    "network": {
        "desc": "数据库连接超时，订单服务报 Connection timed out",
        "root": "数据库连接池耗尽导致网络超时（max-pool-size 配置过低）",
        "evidence": [
            ("原始日志", "直接症状", "network: ERROR Connection timed out to 10.0.0.5:3306", Relation.SUPPORTS, 0.9),
            ("系统指标", "致病因素", "metric=latency_ms value=3200", Relation.SUPPORTS, 0.85),
            ("原始日志", "致病因素", "proxy: WARN upstream timeout", Relation.SUPPORTS, 0.7),
            ("RAG案例", "历史先例", "HIST-2024-11: 连接池耗尽", Relation.SUPPORTS, 0.6),
            ("工具输出", "上下文信息", "知识库：连接超时常见根因", Relation.IRRELEVANT, 0.4),
        ],
    },
    "disk": {
        "desc": "日志盘打满，服务无法写入数据，报 No space left on device",
        "root": "日志盘空间打满（log rotation 未启用，日志堆积）",
        "evidence": [
            ("原始日志", "直接症状", "disk: ERROR No space left on device /dev/sda1", Relation.SUPPORTS, 0.95),
            ("系统指标", "致病因素", "metric=disk_full_pct value=0.99", Relation.SUPPORTS, 0.9),
            ("原始日志", "致病因素", "fs: WARN inode usage 95%", Relation.SUPPORTS, 0.75),
            ("RAG案例", "历史先例", "HIST-2024-03: 日志盘打满", Relation.SUPPORTS, 0.6),
        ],
    },
    "cpu": {
        "desc": "CPU 负载飙升至 16，出现死锁告警",
        "root": "线程死锁导致 CPU 飙升（锁顺序不一致）",
        "evidence": [
            ("原始日志", "直接症状", "cpu: WARN load average 16.5", Relation.SUPPORTS, 0.85),
            ("原始日志", "致病因素", "java: ERROR thread deadlock detected", Relation.SUPPORTS, 0.9),
            ("系统指标", "致病因素", "metric=load_avg value=16.5", Relation.SUPPORTS, 0.8),
        ],
    },
    "config": {
        "desc": "服务启动失败，报 bean creation failed",
        "root": "配置错误导致启动失败（环境变量 DB_URL 缺失）",
        "evidence": [
            ("原始日志", "直接症状", "boot: FATAL bean creation failed, missing db.url", Relation.SUPPORTS, 0.9),
            ("原始日志", "致病因素", "config: ERROR invalid port in application.yml", Relation.SUPPORTS, 0.8),
            ("RAG案例", "历史先例", "HIST-2024-05: 启动失败，DB_URL 缺失", Relation.SUPPORTS, 0.65),
        ],
    },
}


# ---------- BGL 真实数据加载 ----------

# BGL 告警标签 → 论文8类故障类型
_BGL_LABEL_TO_FAULT: dict[str, str] = {
    "APPREAD":   "network",
    "APPSEV":    "network",
    "APPTO":     "network",
    "APPRES":    "network",
    "KERNREC":   "network",
    "KERNDTLB":  "memory",
    "KERNSTOR":  "memory",
    "KERNRTSP":  "service_crash",
    "KERNTERM":  "service_crash",
    "KERNMNTF":  "disk",
    "APPOUT":    "disk",
    "APPCHILD":  "config",
}

# BGL 告警标签 → 中文根因描述
_BGL_ROOT_CAUSE: dict[str, str] = {
    "APPREAD":   "通信链路中断：ciod 无法从控制流读取消息前缀，socket连接异常断开",
    "APPSEV":    "通信链路中断：ciod socket 连接被远端重置（Link severed）",
    "APPTO":     "网络拥塞或目标不可达：ciod socket 连接超时（Connection timed out）",
    "APPRES":    "网络异常：ciod socket 连接被对端重置（Connection reset by peer）",
    "KERNREC":   "网络硬件错误：树网络上接收到错误类型的数据包",
    "KERNDTLB":  "内存管理单元异常：数据TLB错误中断，可能由内存硬件故障或地址越界触发",
    "KERNSTOR":  "内存子系统故障：数据存储中断，DDR或L3缓存可能发生不可纠正错误",
    "KERNRTSP":  "运行时系统崩溃：rts panic 停止执行，通常由不可恢复的硬件或软件错误触发",
    "KERNTERM":  "内核级致命错误：rts kernel terminated，消息头异常导致内核终止",
    "KERNMNTF":  "存储挂载失败：Lustre 并行文件系统挂载失败，磁盘或网络存储不可用",
    "APPOUT":    "存储I/O错误：ciod 无法切换工作目录，磁盘或文件系统 I/O 异常",
    "APPCHILD":  "配置错误：节点映射文件损坏或无子进程可用，导致 ciod 初始化失败",
}


def _parse_bgl_structured(path: Path | None = None) -> list[dict]:
    """解析 BGL 结构化 CSV，返回行列表。"""
    path = path or settings.paths.loghub_dir / "BGL" / "BGL_2k.log_structured.csv"
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def _bgl_content_clean(content: str) -> str:
    """清洗 BGL 日志内容：去首尾空白，截断过长内容。"""
    c = content.strip().strip('"')
    return c if len(c) <= 500 else c[:497] + "..."


def _bgl_fault_description(label: str, node: str, content: str) -> str:
    """从 BGL 告警生成中文故障描述。"""
    fault_type = _BGL_LABEL_TO_FAULT.get(label, "service_crash")
    type_names = {
        "memory": "内存故障", "network": "网络故障", "disk": "磁盘/存储故障",
        "cpu": "CPU故障", "config": "配置错误", "service_crash": "服务崩溃",
        "data_corruption": "数据损坏", "security": "安全事件",
    }
    return f"[BGL] 节点 {node} 发生{type_names.get(fault_type, '未知故障')}（{label}）：{_bgl_content_clean(content)[:200]}"


def load_bgl_samples(
    context_window: int = 5,
    seed: int = 42,
) -> list[FaultSample]:
    """从 BGL 2k 结构化 CSV 构造 FaultSample 列表。

    策略：
    1. 识别所有非 "-" 告警行（Label 列）
    2. 每条告警取前后各 context_window 行作为上下文证据
    3. 相同 EventTemplate 的其他告警作为"历史先例"证据
    4. 每标签最多 15 条，保证 500 样本目标的多样性
    5. 额外生成 ~10% 幻觉样本（level=0 日常误判）

    .. note::
        若已用 ``experiments.data.preprocess`` 从全量 BGL 日志生成
        ``data/samples/bgl_samples.json``，优先返回该结果；
        2k 结构化 CSV 仅作为未下载全量数据时的兜底。
    """
    processed = load_processed_samples("bgl")
    if processed:
        return processed

    rows = _parse_bgl_structured()
    rng = random.Random(seed)

    # 找到所有告警行索引
    alert_indices = [i for i, r in enumerate(rows) if r["Label"] != "-"]

    samples: list[FaultSample] = []
    label_counts: dict[str, int] = {}
    max_per_label = 15

    for ai in alert_indices:
        row = rows[ai]
        label = row["Label"]
        fault_type = _BGL_LABEL_TO_FAULT.get(label, "service_crash")
        root_cause = _BGL_ROOT_CAUSE.get(
            label, f"BGL {label} 告警：{_bgl_content_clean(row['Content'])[:100]}"
        )
        node = row.get("Node", "unknown")
        content = _bgl_content_clean(row["Content"])
        event_id = row.get("EventId", "")

        # 控制每标签样本数
        if label_counts.get(label, 0) >= max_per_label:
            continue
        label_counts[label] = label_counts.get(label, 0) + 1

        sid = f"bgl_{label}_{label_counts[label]:03d}"

        evidence_specs: list[tuple] = []

        # 证据1：告警行自身 → 直接症状
        evidence_specs.append((
            "原始日志", "直接症状", f"[BGL {label}] {content}",
            Relation.SUPPORTS, 0.90,
        ))

        # 证据2-4：上下文窗口（前后各 context_window 行，取3条）
        start = max(0, ai - context_window)
        end = min(len(rows), ai + context_window + 1)
        ctx_lines = [
            r2 for j, r2 in enumerate(rows[start:end], start=start)
            if j != ai and rows[j]["Label"] == "-"
        ]
        for j, cr in enumerate(ctx_lines[:3]):
            ctx_content = _bgl_content_clean(cr["Content"])
            ctx_level = cr.get("Level", "INFO")
            if ctx_level in ("FATAL", "ERROR"):
                evidence_specs.append((
                    "原始日志", "致病因素",
                    f"[BGL 邻近 {ctx_level}] {ctx_content}",
                    Relation.SUPPORTS, 0.75,
                ))
            elif ctx_level == "WARN" or "error" in ctx_content.lower():
                evidence_specs.append((
                    "原始日志", "致病因素",
                    f"[BGL 邻近 {ctx_level}] {ctx_content}",
                    Relation.SUPPORTS, 0.65,
                ))
            else:
                evidence_specs.append((
                    "原始日志", "上下文信息",
                    f"[BGL 邻近 {ctx_level}] {ctx_content}",
                    Relation.IRRELEVANT, 0.35,
                ))

        # 证据5：同一 EventTemplate 的全局出现 → 历史先例
        same_event_count = sum(1 for r in rows if r.get("EventId") == event_id)
        if same_event_count > 1:
            evidence_specs.append((
                "RAG案例", "历史先例",
                f"BGL 全量日志中 EventId={event_id} 共出现 {same_event_count} 次",
                Relation.SUPPORTS, 0.55,
            ))

        # 证据6：系统指标推断
        if "corrected" in content.lower() or "error" in content.lower():
            evidence_specs.append((
                "系统指标", "致病因素",
                f"节点 {node} 硬件错误计数上升（BGL {label} 告警触发）",
                Relation.SUPPORTS, 0.70,
            ))

        # 确定充分性等级：FATAL→3, ERROR→2/3, 其他→1/2/3
        level = row.get("Level", "INFO")
        if level == "FATAL":
            sufficiency = 3
        elif level == "ERROR":
            sufficiency = rng.choices([2, 3], weights=[3, 7])[0]
        else:
            sufficiency = rng.choices([1, 2, 3], weights=[3, 4, 3])[0]

        samples.append(FaultSample(
            sample_id=sid, dataset="bgl",
            fault_description=_bgl_fault_description(label, node, content),
            fault_type=fault_type,
            root_cause=root_cause,
            root_cause_correct=True,
            sufficiency_level=sufficiency,
            is_hallucination=False,
            evidence_specs=evidence_specs,
        ))

    # 生成幻觉样本（~10%），用日常健康检查日志伪装
    covered_types = list({s.fault_type for s in samples}) or ["network"]
    n_hallucination = max(1, len(samples) // 10)
    for i in range(n_hallucination):
        ft = rng.choice(covered_types)
        evidence_specs = [
            ("原始日志", "直接症状", "kernel: INFO routine health check completed successfully", Relation.SUPPORTS, 0.88),
            ("原始日志", "上下文信息", "syslog: INFO periodic disk usage report normal", Relation.IRRELEVANT, 0.30),
            ("系统指标", "上下文信息", "metric=mem_usage value=0.45 (normal range)", Relation.IRRELEVANT, 0.32),
            ("RAG案例", "历史先例", "HIST-halluc-01: routine check normally needs no action", Relation.IRRELEVANT, 0.28),
        ]
        samples.append(FaultSample(
            sample_id=f"bgl_hall_{i:03d}", dataset="bgl",
            fault_description=f"[BGL 幻觉] 节点日志中频繁出现 routine health check 但无实际故障信号",
            fault_type=ft, root_cause="日常维护操作被误判为故障（无实际根因）",
            root_cause_correct=False,
            sufficiency_level=0, is_hallucination=True,
            evidence_specs=evidence_specs,
        ))

    return samples


def load_hdfs_samples() -> list[FaultSample]:
    """从 HDFS 日志构造 FaultSample。

    .. note::
        优先级：``data/samples/hdfs_samples.json``（preprocess.py 由全量
        HDFS_v1 + anomaly_label.csv 生成）> 仓库自带 2k 样例。
        HDFS_2k.log 仅含 INFO/WARN，此处按 WARN 行构造少量低充分性样本兜底。
    """
    processed = load_processed_samples("hdfs")
    if processed:
        return processed

    hdfs_log = settings.paths.loghub_dir / "HDFS" / "HDFS_2k.log_structured.csv"
    if not hdfs_log.exists():
        return []

    samples: list[FaultSample] = []
    warn_lines: list[dict] = []
    with open(hdfs_log, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("Level", "") == "WARN":
                warn_lines.append(r)

    for i, row in enumerate(warn_lines[:50]):
        content = _bgl_content_clean(row["Content"])
        component = row.get("Component", "unknown")
        sid = f"hdfs_warn_{i:03d}"
        samples.append(FaultSample(
            sample_id=sid, dataset="hdfs",
            fault_description=f"[HDFS WARN] {component}: {content[:200]}",
            fault_type="network",
            root_cause=f"HDFS {component} 警告：{content[:100]}",
            root_cause_correct=True,
            sufficiency_level=1,
            is_hallucination=False,
            evidence_specs=[
                ("原始日志", "直接症状", f"[HDFS WARN] {content}", Relation.SUPPORTS, 0.65),
                ("系统指标", "致病因素", f"HDFS {component} 指标异常", Relation.SUPPORTS, 0.55),
            ],
        ))

    return samples


def load_real_samples(dataset: str = "bgl") -> list[FaultSample]:
    """统一的真实数据加载入口。

    Parameters
    ----------
    dataset : str
        "bgl" — 仅 BGL
        "hdfs" — 仅 HDFS（如不可用返回空列表）
        "auto" — 优先级 BGL > HDFS > 合成数据

    Returns
    -------
    list[FaultSample]
    """
    if dataset == "bgl":
        return load_bgl_samples()
    elif dataset == "hdfs":
        hdfs = load_hdfs_samples()
        return hdfs  # 可能为空
    elif dataset == "auto":
        bgl = load_bgl_samples()
        if bgl:
            return bgl
        hdfs = load_hdfs_samples()
        if hdfs:
            return hdfs
        return generate_synthetic_samples()
    else:
        return generate_synthetic_samples()


def _simple_embedding(text: str, dim: int = 64) -> list[float]:
    """文本嵌入：真模型 all-MiniLM-L6-v2 + PCA 64 维（见 embedding.py）。

    sentence-transformers 不可用时模块内部自动退化为确定性 hash 嵌入。
    """
    from src.evidence_graph.embedding import embed_one
    return embed_one(text)


def build_evidence_graph_from_sample(sample: FaultSample,
                                     params: dict[str, float],
                                     fault_time: float | None = None,
                                     inject_hallucination: bool = False,
                                     donor_contents: list[str] | None = None,
                                     n_hallucination: int = 3,
                                     hall_llm_conf: float = 0.9,
                                     hall_age_hours: float = 0.0,
                                     ) -> EvidenceGraph:
    """从样本规格构建证据图（含 4 因子评分、嵌入）。"""
    ft = fault_time or time.time()
    root = sample.root_cause
    G = EvidenceGraph(root, fault_time=ft)
    root_emb = _simple_embedding(root)
    G.graph.nodes[ROOT_NODE_ID]["embedding"] = root_emb

    rng = random.Random(hash(sample.sample_id) & 0xFFFFFFFF)
    for i, spec in enumerate(sample.evidence_specs):
        src, etype, content, relation, llm_conf = spec
        ev = EvidenceNode(
            eid=f"{sample.sample_id}_ev{i}",
            source=EvidenceSource(src),
            e_type=EvidenceType(etype),
            content=content,
            relation=relation,
            timestamp=ft - rng.randint(0, 3600),
            llm_confidence=llm_conf,
            embedding=_simple_embedding(content),
            extraction_method="llm",
        )
        ev.confidence = score_evidence(ev, root_emb, ft, params)
        G.add_evidence(ev)

    # 幻觉注入：「自信的幻觉」——借同数据集真实故障证据的内容（语义贴近
    # 当前根因表述、但对当前根因不构成真支持），以高置信标注为 supports，
    # 且置信度不打折。模拟 LLM 检索污染/张冠李戴型幻觉：表面完全合格，
    # 只有语义级检验（VRC/GNN）才能识破。语义离谱或低置信的假证据
    # 对任何判定系统都无威胁，实验将失去区分度。
    if inject_hallucination:
        N_HALL = max(1, int(n_hallucination))
        h_rng = random.Random(hash(sample.sample_id + "_hall") & 0xFFFFFFFF)
        if donor_contents and len(donor_contents) >= N_HALL:
            picks = h_rng.sample(donor_contents, N_HALL)
        elif donor_contents:
            picks = [donor_contents[i % len(donor_contents)] for i in range(N_HALL)]
        else:
            picks = ["routine: INFO health check ok every 30s"] * N_HALL
        for k, content in enumerate(picks):
            ev = EvidenceNode(
                eid=f"{sample.sample_id}_hall{k}",
                source=EvidenceSource.RAW_LOG,
                e_type=EvidenceType.DIRECT_SYMPTOM,
                content=content,
                relation=Relation.SUPPORTS,  # 假阳性：高置信假支持
                # hall_age_hours>0：模拟"检索到陈旧案例"型幻觉（时间相关性低）
                timestamp=ft - 60 - k - hall_age_hours * 3600,
                llm_confidence=hall_llm_conf,
                embedding=_simple_embedding(content),
            )
            ev.confidence = score_evidence(ev, root_emb, ft, params)
            G.add_evidence(ev)

    return G


def generate_synthetic_samples(n_per_type: int = 50,
                               seed: int = 42) -> list[FaultSample]:
    """生成合成样本：每种故障类型 n_per_type 条，共 5×50=250 条。"""
    rng = random.Random(seed)
    samples: list[FaultSample] = []
    for ft, tpl in _SYNTH_TEMPLATES.items():
        for i in range(n_per_type):
            sid = f"synth_{ft}_{i:03d}"
            # 随机充分性等级：让数据覆盖 0..3
            level = rng.choices([0, 1, 2, 3], weights=[2, 3, 3, 4])[0]
            # level 0 的样本标记为幻觉
            is_hall = (level == 0)
            samples.append(FaultSample(
                sample_id=sid, dataset="synthetic",
                fault_description=tpl["desc"], fault_type=ft,
                root_cause=tpl["root"],
                sufficiency_level=level, is_hallucination=is_hall,
                evidence_specs=list(tpl["evidence"]),
            ))
    return samples


def generate_synthetic_clean_graphs(n: int = 100,
                                    seed: int = 42) -> list[EvidenceGraph]:
    """生成 100 条干净证据图（用于 GNN 训练精标注 + E3 关键边实验）。"""
    samples = generate_synthetic_samples(n_per_type=20, seed=seed)
    samples = samples[:n]
    graphs = []
    for s in samples:
        g = build_evidence_graph_from_sample(s, DEFAULT_PARAMS)
        graphs.append(g)
    return graphs


# ---------- 持久化 ----------
def save_samples(samples: list[FaultSample], path: Path | None = None) -> Path:
    settings.paths.ensure()
    if path is None:
        ds = samples[0].dataset if samples else "unknown"
        path = settings.paths.samples_dir / f"{ds}_samples.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in samples], f, ensure_ascii=False, indent=2)
    return path


def load_samples(source: str = "auto",
                 path: Path | None = None,
                 force_reload: bool = False) -> list[FaultSample]:
    """统一的样本加载入口。

    Parameters
    ----------
    source : str
        "bgl" — 从 BGL 真实数据构建（自动缓存到 JSON）
        "hdfs" — 从 HDFS 构建
        "synthetic" — 仅合成样本
        "auto" — 优先 BGL 缓存 → BGL 实时构建 → 合成（默认）
    path : Path | None
        直接指定 JSON 文件路径（忽略 source）
    force_reload : bool
        True 时跳过缓存，重新构建
    """
    # 直接指定 JSON 路径
    if path is not None:
        return _load_from_json(path)

    # 尝试 BGL 缓存
    bgl_cache = settings.paths.samples_dir / "bgl_samples.json"
    if source in ("auto", "bgl") and bgl_cache.exists() and not force_reload:
        return _load_from_json(bgl_cache)

    if source == "bgl":
        samples = load_bgl_samples()
        if samples:
            save_samples(samples, bgl_cache)
        return samples

    if source == "hdfs":
        samples = load_hdfs_samples()
        if samples:
            save_samples(samples, settings.paths.samples_dir / "hdfs_samples.json")
        return samples

    if source == "auto":
        # 检查 BGL 数据是否可用
        bgl_csv = settings.paths.loghub_dir / "BGL" / "BGL_2k.log_structured.csv"
        if bgl_csv.exists():
            samples = load_bgl_samples()
            if samples:
                save_samples(samples, bgl_cache)
                return samples
        hdfs = load_hdfs_samples()
        if hdfs:
            save_samples(hdfs, settings.paths.samples_dir / "hdfs_samples.json")
            return hdfs
        # 回退合成
        samples = generate_synthetic_samples()
        save_samples(samples, settings.paths.samples_dir / "synthetic_samples.json")
        return samples

    if source == "synthetic":
        samples = generate_synthetic_samples()
        save_samples(samples, settings.paths.samples_dir / "synthetic_samples.json")
        return samples

    # 兜底：合成数据
    return generate_synthetic_samples()


def _load_from_json(path: Path) -> list[FaultSample]:
    """从 JSON 文件反序列化 FaultSample 列表。"""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = []
    for r in raw:
        specs = [(s[0], s[1], s[2], Relation(s[3]), s[4])
                 for s in r.get("evidence_specs", [])]
        out.append(FaultSample(
            sample_id=r["sample_id"], dataset=r.get("dataset", "unknown"),
            fault_description=r["fault_description"], fault_type=r["fault_type"],
            root_cause=r["root_cause"],
            root_cause_correct=r.get("root_cause_correct", True),
            sufficiency_level=r["sufficiency_level"],
            is_hallucination=r.get("is_hallucination", False),
            evidence_specs=specs,
        ))
    return out


def load_processed_samples(dataset: str) -> list[FaultSample]:
    """读取 ``preprocess.py`` 由全量日志生成的 ``data/samples/<dataset>_samples.json``。

    该文件通过 ``python -m experiments.data.preprocess --dataset <dataset>`` 产出；
    不存在时返回空列表，调用方回退到 2k 样例或合成数据。
    """
    path = settings.paths.samples_dir / f"{dataset}_samples.json"
    if not path.exists():
        return []
    return _load_from_json(path)


def stratified_sample(samples: list[FaultSample], n: int, seed: int = 42,
                      key: str = "fault_type") -> list[FaultSample]:
    """从样本池按故障类型分层随机抽取 ``n`` 条（子抽样工具）。

    主实验已改为直接使用全量样本池（不另抽子集）；本函数仅用于
    阈值标定、多种子稳健性检验等需要子抽样的场景。

    - 配额：每类均分底额，剩余名额在未满的类之间轮转补齐，避免大类垄断；
    - 固定 ``seed`` 保证同一参数下抽取结果可复现；
    - ``n >= len(samples)`` 时原样返回（打乱顺序）。
    """
    if n >= len(samples):
        return list(samples)

    rng = random.Random(seed)
    groups: dict[str, list[FaultSample]] = defaultdict(list)
    for s in samples:
        groups[str(getattr(s, key))].append(s)
    for items in groups.values():
        rng.shuffle(items)

    keys = sorted(groups, key=lambda k: -len(groups[k]))
    alloc = {k: 0 for k in keys}
    remaining = n
    base = n // len(keys)
    for k in keys:
        take = min(base, len(groups[k]))
        alloc[k] = take
        remaining -= take
    while remaining > 0:
        progressed = False
        for k in keys:
            if remaining <= 0:
                break
            if alloc[k] < len(groups[k]):
                alloc[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    out: list[FaultSample] = []
    for k in keys:
        out.extend(groups[k][:alloc[k]])
    return out
