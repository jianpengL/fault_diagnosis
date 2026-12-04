"""评估指标计算。

对应开题报告 §4.4 评估指标体系汇总。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

try:
    from scipy.stats import spearmanr
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

try:
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False


def hallucination_suppression_rate(predictions: Sequence[str],
                                  levels: Sequence[int]) -> float:
    """幻觉抑制率：将「明确不足(0)」样本正确判为 INSUFFICIENT 的比例。

    predictions: 'SUFFICIENT' / 'INSUFFICIENT'
    levels: 0..3 充分性等级
    """
    target = [i for i, lv in enumerate(levels) if lv == 0]
    if not target:
        return 0.0
    correct = sum(1 for i in target if predictions[i] == "INSUFFICIENT")
    return correct / len(target)


def correct_pass_rate(predictions: Sequence[str],
                      levels: Sequence[int]) -> float:
    """正确通过率：将「充分(3)」样本正确判为 SUFFICIENT 的比例。"""
    target = [i for i, lv in enumerate(levels) if lv == 3]
    if not target:
        return 0.0
    correct = sum(1 for i in target if predictions[i] == "SUFFICIENT")
    return correct / len(target)


def f1_binary(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def precision_recall(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[float, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return prec, rec


def spearman_corr(scores: Sequence[float], labels: Sequence[float]) -> float:
    if _HAS_SCIPY:
        rho, _ = spearmanr(scores, labels)
        return float(rho) if rho == rho else 0.0
    # fallback：真 Spearman（先秩变换再算 Pearson），不能直接用 Pearson 代替
    if len(scores) < 3:
        return 0.0
    s = np.asarray(scores, dtype=np.float64)
    l = np.asarray(labels, dtype=np.float64)
    if s.std() == 0 or l.std() == 0:
        return 0.0
    rs = np.argsort(np.argsort(s)).astype(np.float64)
    rl = np.argsort(np.argsort(l)).astype(np.float64)
    return float(np.corrcoef(rs, rl)[0, 1])


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Brier 校准分数（越低越好）。"""
    if not probs:
        return 0.0
    return float(np.mean([(p - lab) ** 2 for p, lab in zip(probs, labels)]))


def mcnemar_test(b_correct: list[bool], a_correct: list[bool]) -> dict:
    """McNemar 检验：配对比较两个系统。返回 {statistic, p_value, odds_ratio}。"""
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1) if (n01 + n10) else 0.0
    # 近似 p 值（χ²1）
    try:
        from scipy.stats import chi2
        p = 1 - chi2.cdf(stat, df=1)
    except Exception:
        p = float("nan")
    odds = n01 / max(n10, 1)
    return {"statistic": float(stat), "p_value": float(p),
            "odds_ratio": float(odds), "n01": n01, "n10": n10}
