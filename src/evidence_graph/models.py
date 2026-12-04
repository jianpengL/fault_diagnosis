"""证据图数据结构定义。

对应开题报告 §4.2 证据图建模模块。证据节点为六元组，以根因假设 R 为中心，
证据节点围绕 R 形成有向证据图。图用 NetworkX DiGraph 承载，节点/边携带
结构化属性，便于 VRC 与 GNN 直接消费。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional

import networkx as nx


class Relation(str, Enum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    IRRELEVANT = "irrelevant"


class EvidenceSource(str, Enum):
    RAW_LOG = "原始日志"
    RAG_CASE = "RAG案例"
    METRIC = "系统指标"
    TOOL_OUTPUT = "工具输出"


class EvidenceType(str, Enum):
    DIRECT_SYMPTOM = "直接症状"
    PATHOGENIC_FACTOR = "致病因素"
    HISTORICAL_PRECEDENT = "历史先例"
    CONTEXT_INFO = "上下文信息"


@dataclass
class EvidenceNode:
    """证据节点（六元组）。

    e_i = (source, type, content, confidence, relation, extraction_method)
    """
    eid: str
    source: EvidenceSource
    e_type: EvidenceType
    content: str
    confidence: float = 0.5           # 证据可信度（4因子加权）
    relation: Relation = Relation.IRRELEVANT
    extraction_method: str = "llm"    # llm | tool | rag
    timestamp: float = 0.0            # epoch 秒；0 表示不可用
    llm_confidence: float = 0.5       # LLM 关系标注置信度
    embedding: Optional[list[float]] = None  # 语义嵌入（64维）
    is_error: int = 0                 # GNN 训练标签：1=注入的错误边
    ground_truth_relation: Optional[Relation] = None  # 人工标注真值

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source.value
        d["e_type"] = self.e_type.value
        d["relation"] = self.relation.value
        if self.ground_truth_relation is not None:
            d["ground_truth_relation"] = self.ground_truth_relation.value
        return d


@dataclass
class EvidenceEdge:
    """证据 → 根因 的有向边。"""
    source_id: str       # 证据节点 id
    target_id: str       # 根因节点 id（通常为 "R"）
    relation: Relation
    weight: float        # 边权重 = 证据 confidence（经 GNN 降权后可调整）
    llm_confidence: float = 0.5


ROOT_NODE_ID = "R"


class EvidenceGraph:
    """以根因 R 为中心的有向证据图 G = (V_E ∪ {R}, L)。

    节点：根因 R + 若干 EvidenceNode。
    边：EvidenceEdge，类型 supports / contradicts / irrelevant。
    """

    def __init__(self, root_cause: str, fault_time: float = 0.0):
        self.graph: nx.DiGraph = nx.DiGraph()
        self.root_cause: str = root_cause
        self.fault_time: float = fault_time
        # 中心节点 R
        self.graph.add_node(
            ROOT_NODE_ID,
            kind="root",
            content=root_cause,
            embedding=None,
        )

    # ---------- 节点/边管理 ----------
    def add_evidence(self, ev: EvidenceNode) -> None:
        self.graph.add_node(
            ev.eid,
            kind="evidence",
            data=ev,
        )
        # 同步添加到 R 的边
        self._add_edge_to_root(ev)

    def _add_edge_to_root(self, ev: EvidenceNode) -> None:
        if ev.relation == Relation.IRRELEVANT:
            # irrelevant 也记录为边，便于情景B候选与 GNN 全图训练
            self.graph.add_edge(
                ev.eid, ROOT_NODE_ID,
                relation=Relation.IRRELEVANT,
                weight=ev.confidence,
                llm_confidence=ev.llm_confidence,
            )
        else:
            self.graph.add_edge(
                ev.eid, ROOT_NODE_ID,
                relation=ev.relation,
                weight=ev.confidence,
                llm_confidence=ev.llm_confidence,
            )

    def update_edge_weight(self, eid: str, new_weight: float) -> None:
        """GNN 降权后更新边权重。"""
        if self.graph.has_edge(eid, ROOT_NODE_ID):
            self.graph[eid][ROOT_NODE_ID]["weight"] = new_weight

    def remove_edge_to_root(self, eid: str) -> None:
        if self.graph.has_edge(eid, ROOT_NODE_ID):
            self.graph.remove_edge(eid, ROOT_NODE_ID)

    def add_hypothetical_support(self, eid: str, w_hyp: float) -> None:
        """情景B：添加假想 supports 边（不改变节点 relation 属性）。"""
        self.graph.add_edge(
            eid, ROOT_NODE_ID,
            relation=Relation.SUPPORTS,
            weight=w_hyp,
            llm_confidence=0.0,
            hypothetical=True,
        )

    # ---------- 查询 ----------
    def supports(self) -> list[tuple[str, str, float]]:
        return [
            (u, v, d["weight"])
            for u, v, d in self.graph.edges(data=True)
            if d.get("relation") == Relation.SUPPORTS
        ]

    def contradicts(self) -> list[tuple[str, str, float]]:
        return [
            (u, v, d["weight"])
            for u, v, d in self.graph.edges(data=True)
            if d.get("relation") == Relation.CONTRADICTS
        ]

    def irrelevants(self) -> list[str]:
        return [
            u for u, v, d in self.graph.edges(data=True)
            if d.get("relation") == Relation.IRRELEVANT
        ]

    def evidence_nodes(self) -> list[EvidenceNode]:
        return [
            d["data"] for n, d in self.graph.nodes(data=True)
            if d.get("kind") == "evidence"
        ]

    def number_of_nodes(self) -> int:
        return self.graph.number_of_nodes()

    def number_of_edges(self) -> int:
        return self.graph.number_of_edges()

    def avg_edge_weight(self) -> float:
        ws = [d["weight"] for _, _, d in self.graph.edges(data=True)]
        return sum(ws) / len(ws) if ws else 0.0

    def support_ratio(self) -> float:
        n = self.number_of_edges()
        return len(self.supports()) / n if n else 0.0

    def contradict_ratio(self) -> float:
        n = self.number_of_edges()
        return len(self.contradicts()) / n if n else 0.0

    # ---------- 复制（用于扰动分析） ----------
    def copy(self) -> "EvidenceGraph":
        """深拷贝：节点 data 中的 EvidenceNode 对象必须与原图隔离，
        否则注入/扰动会污染原图（networkx .copy() 仅复制属性字典顶层）。"""
        import copy as _copy
        g = EvidenceGraph(self.root_cause, self.fault_time)
        g.graph = _copy.deepcopy(self.graph)
        return g

    # ---------- 序列化 ----------
    def to_dict(self) -> dict:
        return {
            "root_cause": self.root_cause,
            "fault_time": self.fault_time,
            "nodes": [
                {"id": n, "kind": d.get("kind"), "data": d["data"].to_dict()}
                if d.get("kind") == "evidence"
                else {"id": n, "kind": "root", "content": self.root_cause}
                for n, d in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **{
                    k: (val.value if isinstance(val, Relation) else val)
                    for k, val in d.items()
                }}
                for u, v, d in self.graph.edges(data=True)
            ],
        }


def now_ts() -> float:
    return time.time()


def cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))
