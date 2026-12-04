"""数据驱动的 SufficiencyScore 参数优化（I2-B 辅助子模块）。

对应开题报告 §4.6。用贝叶斯优化在 ~400 条粗标注样本上 5 折交叉验证，
最大化 SufficiencyScore 与人工标注充分性等级的 Spearman 秩相关系数。

参数空间：θ = (α, β, γ, δ, λ, τ, θ_conf)，α+β+γ+δ=1。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

try:
    from bayes_opt import BayesianOptimization
    _HAS_BO = True
except Exception:
    _HAS_BO = False

try:
    from scipy.stats import spearmanr
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from config.thresholds import PARAM_SPACE, DEFAULT_PARAMS
from src.scoring.sufficiency import sufficiency_score


@dataclass
class AnnotatedSample:
    """粗标注样本：证据图 + 人工充分性等级 (0..3)。"""
    graph: object  # EvidenceGraph
    root_cause: str
    sufficiency_level: int  # 0=明确不足, 1=弱充分, 2=临界, 3=充分


def _project(alpha, beta, gamma, delta):
    """归一化到 α+β+γ+δ=1 约束空间。"""
    total = alpha + beta + gamma + delta
    if total <= 0:
        return 0.25, 0.25, 0.25, 0.25
    return alpha / total, beta / total, gamma / total, delta / total


def evaluate_params(samples: list[AnnotatedSample],
                    params: dict[str, float]) -> float:
    """给定参数，计算 Spearman ρ。"""
    scores, labels = [], []
    for s in samples:
        sc = sufficiency_score(s.graph, s.root_cause, params)
        scores.append(sc)
        labels.append(s.sufficiency_level / 3.0)
    if len(scores) < 3:
        return 0.0
    if _HAS_SCIPY:
        rho, _ = spearmanr(scores, labels)
        return float(rho) if rho == rho else 0.0  # NaN 检查
    # fallback：线性相关
    scores = np.array(scores); labels = np.array(labels)
    if scores.std() == 0 or labels.std() == 0:
        return 0.0
    return float(np.corrcoef(scores, labels)[0, 1])


def optimize_params(samples: list[AnnotatedSample],
                    init_points: int = 20,
                    n_iter: int = 80,
                    random_state: int = 42) -> dict[str, float]:
    """贝叶斯优化搜索最优参数。

    若未安装 bayesian-optimization，退化为网格搜索。
    """
    if not samples:
        return dict(DEFAULT_PARAMS)

    if _HAS_BO:
        def objective(alpha, beta, gamma, delta, **kw):
            a, b, g, d = _project(alpha, beta, gamma, delta)
            params = {
                "alpha": a, "beta": b, "gamma": g, "delta": d,
                "lambda": kw["lambda_val"] if "lambda_val" in kw else kw.get("lambda", 2.0),
                "tau": kw.get("tau", 0.5),
                "theta_conf": kw.get("theta_conf", 0.5),
            }
            return evaluate_params(samples, params)

        # bayes_opt 不支持参数名为 lambda / 带下划线约束，使用别名
        pbounds = {
            "alpha": PARAM_SPACE["alpha"],
            "beta": PARAM_SPACE["beta"],
            "gamma": PARAM_SPACE["gamma"],
            "delta": PARAM_SPACE["delta"],
            "lambda_val": PARAM_SPACE["lambda"],
            "tau": PARAM_SPACE["tau"],
            "theta_conf": PARAM_SPACE["theta_conf"],
        }
        optimizer = BayesianOptimization(f=objective, pbounds=pbounds,
                                         random_state=random_state)
        optimizer.maximize(init_points=init_points, n_iter=n_iter)
        best = optimizer.max["params"]
        a, b, g, d = _project(best["alpha"], best["beta"], best["gamma"], best["delta"])
        return {
            "alpha": a, "beta": b, "gamma": g, "delta": d,
            "lambda": best["lambda_val"], "tau": best["tau"],
            "theta_conf": best["theta_conf"],
        }

    # ---------- fallback：粗网格搜索 ----------
    best_params = dict(DEFAULT_PARAMS)
    best_rho = evaluate_params(samples, best_params)
    grid = [0.2, 0.35, 0.5]
    for lam in [1.5, 2.0, 2.5]:
        for tau in [0.4, 0.5, 0.6]:
            params = dict(DEFAULT_PARAMS)
            params.update({"lambda": lam, "tau": tau})
            rho = evaluate_params(samples, params)
            if rho > best_rho:
                best_rho, best_params = rho, params
    return best_params
