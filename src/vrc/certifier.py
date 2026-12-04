"""VRC 因果鲁棒性认证主流程（I1 核心）。

零 LLM 参与：在（经 GNN 降权后的）证据图上执行最小翻转扰动分析，
计算 k_min、置信度，输出联合判决与认证报告。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from src.evidence_graph.models import EvidenceGraph
from src.scoring.sufficiency import sufficiency_score, sufficiency_label
from src.vrc.confidence import confidence_mapping
from src.vrc.sufficient import certify_sufficient
from src.vrc.insufficient import certify_insufficient
from src.vrc.joint_verdict import joint_verdict, Verdict


@dataclass
class VRCReport:
    root_cause: str
    score: float
    label: str                 # SUFFICIENT / INSUFFICIENT
    k_min: float
    confidence: float
    verdict: Verdict
    flip_set: Optional[list[str]] = None        # 情景A关键边
    missing_evidence: Optional[list[str]] = None  # 情景B缺失方向
    note: str = ""
    scores_trace: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "root_cause": self.root_cause,
            "sufficiency_score": round(self.score, 4),
            "sufficiency_label": self.label,
            "k_min": (math.inf if math.isinf(self.k_min) else self.k_min),
            "k_min_str": "∞" if math.isinf(self.k_min) else str(int(self.k_min)),
            "confidence": round(self.confidence, 4),
            "verdict": self.verdict.value,
            "flip_set": self.flip_set,
            "missing_evidence": self.missing_evidence,
            "note": self.note,
            "scores_trace": [round(s, 4) for s in self.scores_trace],
        }


def certify(G: EvidenceGraph, params: dict[str, float],
            K_max: Optional[int] = None) -> VRCReport:
    """VRC 主流程。

    1. 计算 SufficiencyScore
    2. 按当前判定执行情景A或情景B的最小翻转扰动分析
    3. 输出联合判决
    """
    score = sufficiency_score(G, params=params)
    label = sufficiency_label(score, params)

    if label == "SUFFICIENT":
        res = certify_sufficient(G, params, K_max=K_max)
        return VRCReport(
            root_cause=G.root_cause,
            score=score, label=label,
            k_min=res.k_min, confidence=res.confidence,
            verdict=joint_verdict(score, res.confidence, params),
            flip_set=res.flip_set,
            scores_trace=res.scores_trace,
        )
    else:
        res = certify_insufficient(G, params, K_max=K_max)
        return VRCReport(
            root_cause=G.root_cause,
            score=score, label=label,
            k_min=res.k_min, confidence=res.confidence,
            verdict=joint_verdict(score, res.confidence, params),
            missing_evidence=res.missing_evidence,
            note=res.note,
        )
