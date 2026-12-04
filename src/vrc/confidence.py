"""VRC 认证置信度映射 σ_conf(k)。

对应开题报告 §4.3.4。

    confidence(k) = 1 / (1 + exp(-λ_vrc · (k − μ)))

k=3 为拐点（50%），k≥4 较高可靠性，k=1 极度脆弱。
"""
from __future__ import annotations

import math
from config.thresholds import VRC_CONFIG


def confidence_mapping(k_min: float,
                        lambda_vrc: float | None = None,
                        mu: float | None = None) -> float:
    """将 k_min 映射为认证置信度 ∈ (0,1]。"""
    if lambda_vrc is None:
        lambda_vrc = VRC_CONFIG["lambda_vrc"]
    if mu is None:
        mu = VRC_CONFIG["mu"]
    if math.isinf(k_min):
        return 1.0
    # 标准 sigmoid：1 / (1 + exp(-λ·(k−μ)))
    # 令 z = -λ·(k−μ)，则 confidence = 1/(1+exp(z))
    z = -lambda_vrc * (k_min - mu)
    # 数值稳定：z>=0 时 exp(z) 可能溢出，改用 exp(-z) 等价形式
    if z >= 0:
        e = math.exp(-z)
        return e / (1.0 + e)
    else:
        return 1.0 / (1.0 + math.exp(z))
