"""故障类型分类器。

8 种故障类型，基于关键词匹配（嵌入模型可选）。不依赖 LLM 自主决策，
通过可计算的评分函数实现，保证可复现性。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FAULT_TYPES = [
    "memory", "network", "disk", "cpu", "config",
    "service_crash", "data_corruption", "security",
]

FAULT_KEYWORDS_MAP = {
    "memory": ["oom", "out of memory", "memory", "gc", "heap", "leak", "killed"],
    "network": ["timeout", "connection", "refused", "network", "latency", "unreachable"],
    "disk": ["disk", "space", "inode", "no space", "i/o error", "full"],
    "cpu": ["cpu", "load", "deadlock", "starvation", "high load"],
    "config": ["config", "property", "missing", "invalid", "mismatch", "yaml", "env"],
    "service_crash": ["crash", "panic", "segfault", "abort", "restart"],
    "data_corruption": ["corrupt", "checksum", "mismatch", "integrity", "broken"],
    "security": ["denied", "unauthorized", "permission", "attack", "breach"],
}


@dataclass
class FaultClassification:
    fault_type: str
    confidence: float
    scores: dict[str, float]


def classify_fault(description: str) -> FaultClassification:
    """基于关键词命中评分分类故障类型。"""
    text = description.lower()
    scores = {}
    for ft, kws in FAULT_KEYWORDS_MAP.items():
        hits = sum(1 for kw in kws if kw in text)
        scores[ft] = hits / max(len(kws), 1)
    best_ft = max(scores, key=scores.get)
    best_score = scores[best_ft]
    confidence = min(1.0, best_score * 3.0)  # 命中越多置信度越高
    if best_score == 0:
        best_ft = "memory"  # 默认
        confidence = 0.3
    return FaultClassification(fault_type=best_ft, confidence=confidence, scores=scores)
