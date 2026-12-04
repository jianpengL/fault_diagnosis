"""T5: 贝叶斯参数优化（SufficiencyScore 权重搜索）。

对应 TASKS.md T5 / 开题报告 §4.6：
- 1600 条粗标注样本（BGL 800 + HDFS 800，按充分性等级分层，seed=42 可复现）
- 5 折交叉验证：每折 80% 训练集上 BO（init 10 + iter 40），20% 上测 Spearman ρ
- 全量最终 BO（init 20 + iter 80）→ outputs/models/optimal_params.json
- 验收：CV 平均 ρ ≥ 0.5，参数落入 PARAM_SPACE

实现要点：confidence = α·source + β·temporal + γ·semantic + δ·specificity
在建图时固化，若逐参数重建图则 BO 每步要建 1600 张图。此处预计算
全部样本的 4 因子矩阵，objective 内做向量化重算（单次评估亚毫秒级），
使 4 个权重维度真正参与优化（原 param_optimizer.evaluate_params 只有效
作用于 lambda，α/β/γ/δ 是无效维度——本脚本修复该缺陷）。

用法：python -m experiments.t5_optimize_params
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from config.settings import settings
from config.thresholds import PARAM_SPACE, DEFAULT_PARAMS
from src.scoring.factors import compute_factors
from src.evidence_graph.models import ROOT_NODE_ID, Relation
from experiments.data.dataset import (
    load_processed_samples, build_evidence_graph_from_sample)
from src.scoring.param_optimizer import _project

try:
    from bayes_opt import BayesianOptimization
    _HAS_BO = True
except Exception:
    _HAS_BO = False

REL_SUPPORTS = Relation.SUPPORTS.value
REL_CONTRADICTS = Relation.CONTRADICTS.value


def _stratified_1600(pool: list, seed: int = 42) -> list:
    """每数据集按充分性等级分层抽 800 条。"""
    rng = random.Random(seed)
    out = []
    for ds in ("hdfs", "bgl"):
        sub = [s for s in pool if s.dataset == ds]
        by_level: dict[int, list] = {}
        for s in sub:
            by_level.setdefault(s.sufficiency_level, []).append(s)
        target, picked = 800, []
        # 按各等级占比等比例抽取
        total = len(sub)
        for lvl, items in sorted(by_level.items()):
            k = round(target * len(items) / total)
            picked.extend(rng.sample(items, min(k, len(items))))
        # 不足补齐
        rest = [s for s in sub if s not in picked]
        while len(picked) < target and rest:
            picked.append(rest.pop(rng.randrange(len(rest))))
        out.extend(picked[:target])
        print(f"  {ds}: {len(picked)} 条, level 分布 "
              f"{dict(sorted(__import__('collections').Counter(s.sufficiency_level for s in picked).items()))}")
    return out


def _project_clamped(alpha, beta, gamma, delta) -> np.ndarray:
    """归一化到 α+β+γ+δ=1 且逐维落在 PARAM_SPACE 内。

    纯 _project 归一化可能把某维推过 PARAM_SPACE 上界（如 α→0.71 > 0.5）；
    此处迭代"截断到边界 + 剩余质量按可调空间分摊"直至收敛。
    """
    keys = ("alpha", "beta", "gamma", "delta")
    lo = np.array([PARAM_SPACE[k][0] for k in keys])
    hi = np.array([PARAM_SPACE[k][1] for k in keys])
    v = np.array([alpha, beta, gamma, delta], dtype=np.float64)
    total = v.sum()
    v = v / total if total > 0 else np.full(4, 0.25)
    for _ in range(100):
        v = np.clip(v, lo, hi)
        excess = 1.0 - v.sum()
        if abs(excess) < 1e-9:
            break
        room = (hi - v) if excess > 0 else (v - lo)
        total_room = room.sum()
        if total_room <= 1e-12:
            break
        v = np.clip(v + excess * room / total_room, lo, hi)
    return v


def _precompute_factors(samples: list) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """建图一次（默认参数），提取每样本的因子矩阵与 relation 向量。

    返回 (factor_matrices, rel_vectors, levels)：factor_matrices[i] 形状
    (n_edges_i, 4)，列 = [source, temporal, semantic, specificity]。
    """
    from config.thresholds import DEFAULT_PARAMS as DP
    mats, rels, levels = [], [], []
    for s in samples:
        G = build_evidence_graph_from_sample(s, DP)
        root_emb = G.graph.nodes[ROOT_NODE_ID].get("embedding")
        ft = G.fault_time
        f_rows, r_rows = [], []
        for _, data in G.graph.nodes(data=True):
            if data.get("kind") != "evidence":
                continue
            ev = data["data"]
            f = compute_factors(ev, root_emb, ft)
            f_rows.append([f["source"], f["temporal"], f["semantic"],
                           f["specificity"]])
            r_rows.append(1.0 if ev.relation == Relation.SUPPORTS
                          else (-1.0 if ev.relation == Relation.CONTRADICTS else 0.0))
        mats.append(np.array(f_rows, dtype=np.float64))
        rels.append(np.array(r_rows, dtype=np.float64))
        levels.append(s.sufficiency_level / 3.0)
    return mats, rels, np.array(levels)


def _scores_for(mats: list[np.ndarray], rels: list[np.ndarray],
                weights: np.ndarray, lam: float) -> np.ndarray:
    """向量化重算：confidence = F·w，S = sigmoid(Σ_supp − λ·Σ_cont)。"""
    out = np.empty(len(mats))
    for i, (F, r) in enumerate(zip(mats, rels)):
        conf = F @ weights                      # 每条边 confidence
        s_sup = float(conf[r > 0].sum())
        s_con = float(conf[r < 0].sum())
        raw = s_sup - lam * s_con
        out[i] = 1.0 / (1.0 + np.exp(-raw)) if raw >= 0 else np.exp(raw) / (1.0 + np.exp(raw))
    return out


def _rho(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(scores) < 3 or np.std(scores) == 0:
        return 0.0
    r, _ = spearmanr(scores, labels)
    return float(r) if r == r else 0.0


def _bo_optimize(mats, rels, labels, init_points: int, n_iter: int,
                 seed: int = 42) -> tuple[dict, float]:
    """BO 搜索，返回最优参数与该参数下的 ρ。"""
    def objective(alpha, beta, gamma, delta, lambda_val, tau, theta_conf):
        w = _project_clamped(alpha, beta, gamma, delta)
        scores = _scores_for(mats, rels, w, lambda_val)
        return _rho(scores, labels)

    if not _HAS_BO:
        # 网格 fallback
        best, best_p = -1.0, dict(DEFAULT_PARAMS)
        for lam in (1.0, 1.5, 2.0, 2.5, 3.0):
            for a in (0.2, 0.35, 0.5):
                w = np.array(_project(a, 0.2, 0.25, 0.15))
                r = _rho(_scores_for(mats, rels, w, lam), labels)
                if r > best:
                    best, best_p = r, {"alpha": w[0], "beta": w[1],
                                       "gamma": w[2], "delta": w[3], "lambda": lam,
                                       "tau": 0.6, "theta_conf": 0.9}
        return best_p, best

    pbounds = {k: PARAM_SPACE[k] for k in
               ("alpha", "beta", "gamma", "delta", "lambda", "tau", "theta_conf")}
    pbounds["lambda_val"] = pbounds.pop("lambda")
    opt = BayesianOptimization(f=objective, pbounds=pbounds,
                               random_state=seed, verbose=0)
    opt.maximize(init_points=init_points, n_iter=n_iter)
    p = opt.max["params"]
    w = _project_clamped(p["alpha"], p["beta"], p["gamma"], p["delta"])
    params = {"alpha": w[0], "beta": w[1], "gamma": w[2], "delta": w[3],
              "lambda": p["lambda_val"], "tau": p["tau"],
              "theta_conf": p["theta_conf"]}
    rho = _rho(_scores_for(mats, rels, w, p["lambda_val"]), labels)
    return params, rho


def main() -> None:
    print("[T5] 加载样本池…")
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    samples = _stratified_1600(pool, seed=42)
    print(f"[T5] 选中 {len(samples)} 条粗标注样本，预计算 4 因子矩阵…")
    t0 = time.time()
    mats, rels, labels = _precompute_factors(samples)
    n_edges = sum(len(m) for m in mats)
    print(f"[T5] {n_edges} 条边因子就绪 ({time.time()-t0:.0f}s)")

    # ---- 5 折 CV：泛化性检查（同数据集不强制分组：ρ 目标为全局秩相关）
    rng = random.Random(42)
    order = list(range(len(samples)))
    rng.shuffle(order)
    k = 5
    folds = [order[i::k] for i in range(k)]
    cv_rhos = []
    print("[T5] 5 折交叉验证:")
    for fi, val_idx in enumerate(folds):
        val_set = set(val_idx)
        tr_idx = [i for i in order if i not in val_set]
        tr_m = [mats[i] for i in tr_idx]; tr_r = [rels[i] for i in tr_idx]
        tr_l = labels[tr_idx]
        params, _ = _bo_optimize(tr_m, tr_r, tr_l, init_points=10, n_iter=40)
        w = np.array([params["alpha"], params["beta"], params["gamma"],
                      params["delta"]])
        va_m = [mats[i] for i in val_idx]; va_r = [rels[i] for i in val_idx]
        va_l = labels[val_idx]
        rho = _rho(_scores_for(va_m, va_r, w, params["lambda"]), va_l)
        cv_rhos.append(rho)
        print(f"  fold {fi}: test ρ={rho:.4f} (λ={params['lambda']:.2f}, "
              f"α={params['alpha']:.2f} β={params['beta']:.2f} "
              f"γ={params['gamma']:.2f} δ={params['delta']:.2f})")
    mean_cv = float(np.mean(cv_rhos))
    print(f"[T5] CV 平均 test ρ = {mean_cv:.4f}")

    # ---- 全量最终优化
    print("[T5] 全量最终 BO (init 20 + iter 80)…")
    t0 = time.time()
    params, rho_full = _bo_optimize(mats, rels, labels, init_points=20, n_iter=80)
    print(f"[T5] 全量 ρ = {rho_full:.4f} ({time.time()-t0:.0f}s)")
    w = np.array([params["alpha"], params["beta"], params["gamma"], params["delta"]])
    default_w = np.array([DEFAULT_PARAMS["alpha"], DEFAULT_PARAMS["beta"],
                          DEFAULT_PARAMS["gamma"], DEFAULT_PARAMS["delta"]])
    rho_default = _rho(_scores_for(mats, rels, default_w, DEFAULT_PARAMS["lambda"]),
                       labels)

    # ---- 验收与落盘
    in_space = all(PARAM_SPACE[k][0] <= v <= PARAM_SPACE[k][1]
                   for k, v in params.items())
    passed = mean_cv >= 0.5 and in_space
    summary = {
        "n_samples": len(samples),
        "n_edges": n_edges,
        "cv": {"folds": k, "per_fold_test_rho": cv_rhos, "mean_test_rho": mean_cv},
        "optimal_params": params,
        "rho_full": rho_full,
        "rho_default_params": rho_default,
        "in_param_space": in_space,
        "passed": passed,
    }
    models_dir = Path(settings.paths.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "optimal_params.json", "w", encoding="utf-8") as f:
        json.dump({"params": params, "rho_full": rho_full,
                   "source": "t5_bayesian_optimization", "seed": 42},
                  f, ensure_ascii=False, indent=2)
    out_dir = Path(settings.paths.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "t5_optimize_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[T5] 默认参数 ρ = {rho_default:.4f} → 优化后 ρ = {rho_full:.4f}")
    print(f"[T5] 参数: {json.dumps(params, ensure_ascii=False)}")
    print(f"[T5] 验收: CV ρ={mean_cv:.4f} ≥ 0.5 且参数在 PARAM_SPACE 内 → "
          f"{'✓ 达标' if passed else '✗ 未达标'}")


if __name__ == "__main__":
    main()
