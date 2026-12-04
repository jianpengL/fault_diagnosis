"""4 因子可信度评分：来源可靠性 / 时间相关性 / 语义相关性 / 特异性。

全部因子可计算、不依赖 LLM。最终 evidence.confidence 由 4 因子加权得到，
权重 (alpha, beta, gamma, delta) 来自参数（可学习，见 param_optimizer）。
"""
from __future__ import annotations

import math
import re
from typing import Sequence

from config.thresholds import FAULT_KEYWORDS
from src.evidence_graph.models import (
    EvidenceNode, EvidenceSource, EvidenceType, cosine_sim,
)

# 来源可靠性基准表（可被实验数据覆盖）
SOURCE_RELIABILITY = {
    EvidenceSource.RAW_LOG: 0.85,
    EvidenceSource.METRIC: 0.80,
    EvidenceSource.RAG_CASE: 0.60,
    EvidenceSource.TOOL_OUTPUT: 0.70,
}


def source_weight(source: EvidenceSource) -> float:
    """因子1：来源可靠性 ∈ [0,1]。"""
    return SOURCE_RELIABILITY.get(source, 0.5)


def temporal_score(evidence_ts: float, fault_ts: float,
                   half_life_hours: float = 2.0) -> float:
    """因子2：时间相关性。距故障时间越近得分越高，指数衰减。

    evidence_ts / fault_ts 为 epoch 秒；不可用（0）时返回中性 0.5。
    """
    if evidence_ts <= 0 or fault_ts <= 0:
        return 0.5
    delta_hours = abs(evidence_ts - fault_ts) / 3600.0
    return math.exp(-delta_hours / half_life_hours)


def semantic_similarity(ev_embedding: list[float] | None,
                        root_embedding: list[float] | None) -> float:
    """因子3：证据嵌入与根因嵌入的余弦相似度 ∈ [0,1]。"""
    if not ev_embedding or not root_embedding:
        return 0.5  # 嵌入不可用时中性
    return cosine_sim(ev_embedding, root_embedding)


def specificity_score(content: str) -> float:
    """因子4：特异性。内容越具体（含数字、故障关键词、结构化痕迹）越高。

    综合考虑：关键词命中、数字密度、错误等级词、词汇丰富度。
    """
    if not content:
        return 0.0
    tokens = re.findall(r"\S+", content)
    n_tokens = max(len(tokens), 1)
    kw_hits = sum(1 for kw in FAULT_KEYWORDS if kw in content)
    digit_ratio = sum(c.isdigit() for c in content) / max(len(content), 1)
    level_words = sum(content.count(w) for w in ["ERROR", "WARN", "FATAL", "fatal"])
    lexical_richness = len(set(tokens)) / n_tokens
    # 加权归一化
    score = (
        min(kw_hits / 5.0, 1.0) * 0.4
        + min(digit_ratio * 10.0, 1.0) * 0.2
        + min(level_words / 3.0, 1.0) * 0.2
        + lexical_richness * 0.2
    )
    return max(0.0, min(1.0, score))


def compute_factors(evidence: EvidenceNode,
                    root_embedding: list[float] | None,
                    fault_ts: float) -> dict[str, float]:
    """返回 4 因子分项得分。"""
    return {
        "source": source_weight(evidence.source),
        "temporal": temporal_score(evidence.timestamp, fault_ts),
        "semantic": semantic_similarity(evidence.embedding, root_embedding),
        "specificity": specificity_score(evidence.content),
    }


def confidence_from_factors(factors: dict[str, float],
                            params: dict[str, float]) -> float:
    """4 因子加权聚合为证据可信度 confidence ∈ [0,1]。

    confidence = α·source + β·temporal + γ·semantic + δ·specificity
    约束 α+β+γ+δ = 1（参数优化时归一化）。
    """
    alpha = params.get("alpha", 0.35)
    beta = params.get("beta", 0.20)
    gamma = params.get("gamma", 0.25)
    delta = params.get("delta", 0.20)
    total = alpha + beta + gamma + delta
    if total <= 0:
        total = 1.0
    alpha, beta, gamma, delta = alpha / total, beta / total, gamma / total, delta / total
    return (
        alpha * factors["source"]
        + beta * factors["temporal"]
        + gamma * factors["semantic"]
        + delta * factors["specificity"]
    )


def score_evidence(evidence: EvidenceNode,
                   root_embedding: list[float] | None,
                   fault_ts: float,
                   params: dict[str, float]) -> float:
    """端到端：4 因子 → confidence。"""
    factors = compute_factors(evidence, root_embedding, fault_ts)
    return confidence_from_factors(factors, params)
