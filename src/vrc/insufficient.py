"""情景B：INSUFFICIENT → SUFFICIENT 翻转（最小扰动分析）。

对应开题报告 §4.3.3 Algorithm: CERTIFY_INSUFFICIENT。
模拟 LLM 假阴性风险：添加 k 条假想 support 边，看结论是否翻转。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from config.thresholds import VRC_CONFIG
from src.evidence_graph.models import EvidenceGraph, EvidenceNode, ROOT_NODE_ID, cosine_sim
from src.scoring.sufficiency import sufficiency_score
from src.vrc.confidence import confidence_mapping


@dataclass
class CertifyInsufficientResult:
    k_min: float
    confidence: float
    missing_evidence: Optional[list[str]]  # 需要补足的证据 id
    note: str = ""


def _root_embedding(G: EvidenceGraph) -> list[float] | None:
    return G.graph.nodes[ROOT_NODE_ID].get("embedding")


def hypothetical_candidates(G: EvidenceGraph) -> list[tuple[str, float]]:
    """情景B 的假想支持候选：(证据 id, 假想权重)，按权重降序。

    只取当前标记为 irrelevant 的证据（无 support/contradict 边），假想权重为
    ``1 - cos(ev, root)``（语义越偏离根因，越可能是缺失的补充证据）。
    """
    w_thresh = VRC_CONFIG["w_hyp_threshold"]
    root_emb = _root_embedding(G)
    candidates: list[tuple[str, float]] = []
    for ev in G.evidence_nodes():
        eid = ev.eid
        edge = G.graph.get_edge_data(eid, ROOT_NODE_ID)
        if edge is None:
            continue
        if edge.get("relation") != "irrelevant":
            continue
        if ev.embedding and root_emb:
            w_hyp = 1.0 - cosine_sim(ev.embedding, root_emb)
        else:
            w_hyp = ev.confidence  # 嵌入缺失时退化为证据可信度
        if w_hyp > w_thresh:
            candidates.append((eid, w_hyp))
    candidates.sort(key=lambda t: t[1], reverse=True)
    return candidates


def certify_insufficient(G: EvidenceGraph, params: dict[str, float],
                         K_max: int | None = None) -> CertifyInsufficientResult:
    """添加假想 support 边，找到使 score ≥ τ 的最小 k。"""
    if K_max is None:
        K_max = VRC_CONFIG["K_MAX"]
    tau = params.get("tau", 0.5)
    candidates = hypothetical_candidates(G)

    for k in range(1, min(K_max, len(candidates)) + 1):
        G_prime = G.copy()
        missing = []
        for i in range(k):
            eid, w_hyp = candidates[i]
            G_prime.add_hypothetical_support(eid, w_hyp)
            missing.append(eid)
        score = sufficiency_score(G_prime, params=params)
        if score >= tau:
            return CertifyInsufficientResult(
                k_min=k,
                confidence=confidence_mapping(
                    k, params.get("lambda_vrc"), params.get("mu")),
                missing_evidence=missing,
            )
    return CertifyInsufficientResult(
        k_min=float("inf"),
        confidence=1.0,
        missing_evidence=None,
        note="即使添加所有候选证据也无法翻转——确实证据不足",
    )
