"""情景A：SUFFICIENT → INSUFFICIENT 翻转（最小扰动分析）。

对应开题报告 §4.3.3 Algorithm: CERTIFY_SUFFICIENT。
模拟 LLM 假阳性风险：删除 k 条权重最小的 support 边，看结论是否翻转。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.thresholds import VRC_CONFIG
from src.evidence_graph.models import EvidenceGraph, ROOT_NODE_ID, Relation
from src.scoring.sufficiency import sufficiency_score
from src.vrc.confidence import confidence_mapping


@dataclass
class CertifySufficientResult:
    k_min: float                   # 最小翻转边数（∞ 表示删尽未翻转）
    confidence: float
    flip_set: Optional[list[str]]  # 被删除的证据 id 列表
    scores_trace: list[float]      # 每次删除后的得分轨迹


def certify_sufficient(G: EvidenceGraph, params: dict[str, float],
                       K_max: int | None = None) -> CertifySufficientResult:
    """删除权重最小的 k 条 support 边，找到使 score < τ 的最小 k。"""
    if K_max is None:
        K_max = VRC_CONFIG["K_MAX"]
    tau = params.get("tau", 0.5)

    # supports 边按权重升序
    supports = sorted(G.supports(), key=lambda t: t[2])  # (u, v, w)
    scores_trace = []
    for k in range(1, min(K_max, len(supports)) + 1):
        G_prime = G.copy()
        flip_set = []
        for i in range(k):
            eid = supports[i][0]
            G_prime.remove_edge_to_root(eid)
            flip_set.append(eid)
        score = sufficiency_score(G_prime, params=params)
        scores_trace.append(score)
        if score < tau:
            return CertifySufficientResult(
                k_min=k,
                confidence=confidence_mapping(
                    k, params.get("lambda_vrc"), params.get("mu")),
                flip_set=flip_set,
                scores_trace=scores_trace,
            )
    # 删到底也未翻转
    return CertifySufficientResult(
        k_min=float("inf"),
        confidence=1.0,
        flip_set=None,
        scores_trace=scores_trace,
    )
