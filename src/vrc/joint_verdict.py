"""VRC 联合判决：充分性得分 + 鲁棒性置信度。

对应开题报告 §4.3.5。

    ACCEPT  : score≥τ 且 confidence≥θ_conf  → 输出根因 + 认证报告
    WARN    : score≥τ 但 confidence<θ_conf   → 输出根因 + 关键边警告
    REJECT  : score<τ                        → 拒绝输出 + 缺失方向
"""
from __future__ import annotations

from enum import Enum


class Verdict(str, Enum):
    ACCEPT = "ACCEPT"
    WARN = "WARN"
    REJECT = "REJECT"


def joint_verdict(score: float, confidence: float,
                  params: dict[str, float]) -> Verdict:
    tau = params.get("tau", 0.5)
    theta_conf = params.get("theta_conf", 0.5)
    if score >= tau and confidence >= theta_conf:
        return Verdict.ACCEPT
    elif score >= tau and confidence < theta_conf:
        return Verdict.WARN
    else:
        return Verdict.REJECT
