"""SufficiencyScore 聚合函数（支持可学习参数）。

对应开题报告 §4.3.2。

    S(G, R) = σ(Σ_support − λ · Σ_contradict)

其中 support/contradict 边的权重来自证据 confidence（可被 GNN 降权）。
sigmoid 归一化到 (0,1)，τ 阈值判定 SUFFICIENT / INSUFFICIENT。
"""
from __future__ import annotations

import math

from src.evidence_graph.models import EvidenceGraph


def sufficiency_score(G: EvidenceGraph, R: str | None = None,
                      params: dict[str, float] | None = None) -> float:
    """计算证据图对根因的聚合充分性得分 ∈ (0,1)。

    参数：
        G: 证据图（边权重已含 confidence / GNN 降权）
        R: 根因（当前实现以图中心节点为准，R 仅作占位）
        params: 至少含 "lambda"（矛盾惩罚系数）
    """
    params = params or {}
    lam = params.get("lambda", 2.0)

    sum_support = sum(w for (_, _, w) in G.supports())
    sum_contradict = sum(abs(w) for (_, _, w) in G.contradicts())

    raw = sum_support - lam * sum_contradict
    # 数值稳定 sigmoid
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    else:
        e = math.exp(raw)
        return e / (1.0 + e)


def is_sufficient(score: float, params: dict[str, float]) -> bool:
    """判定是否充分：score >= τ。"""
    tau = params.get("tau", 0.5)
    return score >= tau


def sufficiency_label(score: float, params: dict[str, float]) -> str:
    return "SUFFICIENT" if is_sufficient(score, params) else "INSUFFICIENT"
