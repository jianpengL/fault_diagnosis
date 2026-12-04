"""E6 v2（核心实验）：数据驱动参数优化的效果（真实数据版）。

对比 C1=人工默认参数 vs C2=T5 贝叶斯优化参数：
SufficiencyScore 与充分性等级的 Spearman ρ、Brier、L0/L3 判别准确率。

数据：真实样本池全量（HDFS+BGL，4000 条）。因子矩阵一次预计算，
两套参数向量化重评（与 T5 完全同口径：confidence = F·w，
S = sigmoid(Σ_supp − λ·Σ_cont)；τ/θ_conf 为 ρ 无效维度）。
T5 优化产物：models/optimal_params.json（5 折 CV mean ρ=0.8797）。

用法：
    python -m experiments.e6_param_optimization
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
import time

import numpy as np

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS
from experiments.data.dataset import load_processed_samples
from experiments.metrics import brier_score, spearman_corr
from experiments.t5_optimize_params import _precompute_factors, _scores_for


def _binary_metrics(scores: np.ndarray, labels: np.ndarray, tau: float) -> dict:
    """L0/L3 判别准确率：score >= tau 视为充分，在 level∈{0,3} 子集上评估。"""
    mask = np.isin(labels * 3, [0, 3])
    if mask.sum() == 0:
        return {"accuracy_l0_l3": None, "n_l0_l3": 0}
    pred_suff = scores[mask] >= tau
    true_suff = labels[mask] >= 0.5
    acc = float((pred_suff == true_suff).mean())
    return {"accuracy_l0_l3": round(acc, 4), "n_l0_l3": int(mask.sum())}


def run_e6() -> dict:
    pool = (load_processed_samples("hdfs") + load_processed_samples("bgl"))
    if not pool:
        raise SystemExit("[E6] 样本池为空，请先运行 experiments.data.preprocess")

    t0 = time.time()
    print(f"[E6] 预计算 {len(pool)} 条样本的 4 因子矩阵…")
    mats, rels, labels = _precompute_factors(pool)
    n_edges = sum(len(m) for m in mats)
    print(f"[E6] {n_edges} 条边因子就绪 ({time.time() - t0:.0f}s)")

    # C1: 人工默认参数
    w_def = np.array([DEFAULT_PARAMS["alpha"], DEFAULT_PARAMS["beta"],
                      DEFAULT_PARAMS["gamma"], DEFAULT_PARAMS["delta"]])
    scores_c1 = _scores_for(mats, rels, w_def, DEFAULT_PARAMS["lambda"])

    # C2: T5 贝叶斯优化参数
    opt_path = settings.paths.models_dir / "optimal_params.json"
    if not opt_path.exists():
        raise SystemExit("[E6] 缺少 models/optimal_params.json，请先运行 T5")
    opt = json.loads(opt_path.read_text(encoding="utf-8")).get("params", {})
    w_opt = np.array([opt["alpha"], opt["beta"], opt["gamma"], opt["delta"]])
    scores_c2 = _scores_for(mats, rels, w_opt, opt["lambda"])

    def _eval(scores: np.ndarray) -> dict:
        res = {
            "spearman_rho": round(spearman_corr(scores.tolist(), labels.tolist()), 4),
            "brier": round(brier_score(scores.tolist(),
                                       [1 if lv >= 0.5 else 0 for lv in labels]), 4),
        }
        res.update(_binary_metrics(scores, labels, tau=0.6))
        return res

    ev_c1, ev_c2 = _eval(scores_c1), _eval(scores_c2)

    summary = {
        "n_samples": len(pool),
        "n_edges": n_edges,
        "protocol": "真实样本池全量；因子矩阵一次预计算，两套参数向量化重评（T5 同口径）",
        "C1_default_params": {**ev_c1, "params": {
            k: DEFAULT_PARAMS[k] for k in ("alpha", "beta", "gamma", "delta", "lambda")}},
        "C2_optimized_params": {**ev_c2, "params": {
            k: round(float(opt[k]), 4) for k in ("alpha", "beta", "gamma", "delta", "lambda")}},
        "rho_gain": round(ev_c2["spearman_rho"] - ev_c1["spearman_rho"], 4),
        "t5_reference": {"mean_test_rho_1600": 0.8797, "rho_default_1600": 0.7784},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    settings.paths.ensure()
    out = settings.paths.results_dir / "e6_param_optimization.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[E6] 结果 → {out}")
    return summary


if __name__ == "__main__":
    summary = run_e6()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
