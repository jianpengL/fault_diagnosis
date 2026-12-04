"""E5 v2（核心实验）：GNN+VRC 联合的性能增益与机制验证（真实数据版）。

对比 C1=B5(纯 VRC 原始图) vs C2=B6(GNN 边质检降权 + VRC 质量提升图)：
  样本级：HSR / CPR / verdict 分布 / score 与 k_min 分布
  边级（核心新增）：GNN 对注入幻觉边的可疑度 AUC 与 @0.5 P/R/F1

数据：preprocess 真实样本池全量（HDFS+BGL），level 0 注入跨类型借边幻觉
（与 E1 完全同口径，样本级结果可与 E1 的 C3/C4 交叉验证）。
参数：T5 证据权重 + T6 VRC 阈值 + E2 score 健康带上界 0.858（三段式判决）。
GNN：T4 定稿 gnn_best.pt（test F1=0.945）。

用法：
    python -m experiments.e5_gnn_vrc_joint            # 全量
    python -m experiments.e5_gnn_vrc_joint --n 200    # 快速验证
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import random
import time

from config.settings import settings
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.e1_hallucination import _experiment_params
from experiments.metrics import correct_pass_rate, hallucination_suppression_rate

# E2 标定的 score 健康带上界（三段式判决，与 E1 C3/C4 一致）
THETA_SCORE_HIGH = 0.858


def _cross_type_donors_fn(pool):
    """幻觉借内容池（与 E1 同逻辑）：按 (dataset, fault_type) 收集真 supports 文本。"""
    donors_by_type: dict[str, list[str]] = {}
    for s in pool:
        if s.dataset not in ("hdfs", "bgl"):
            continue
        key = f"{s.dataset}:{s.fault_type}"
        for spec in s.evidence_specs:
            if spec[3] == "supports":
                donors_by_type.setdefault(key, []).append(spec[2])

    def _donors(s) -> list[str]:
        same_ds = [v for k, v in donors_by_type.items()
                   if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
        other_ds = [v for k, v in donors_by_type.items()
                    if not k.startswith(s.dataset + ":")]
        pool_ = same_ds if sum(map(len, same_ds)) >= 10 else same_ds + other_ds
        return [c for lst in pool_ for c in lst]

    return _donors


def _edge_probs(G, gnn) -> tuple[list[str], list[float]]:
    """GNN 对图内全部边的可疑度（不经阈值过滤，供边级 AUC）。"""
    import torch
    from src.gnn.features import prepare_graph_data

    x, edge_index, edge_attr, edge_ids = prepare_graph_data(G)
    if edge_index.shape[1] == 0:
        return [], []
    device = next(gnn.parameters()).device
    with torch.no_grad():
        p = gnn(torch.from_numpy(x).to(device),
                torch.from_numpy(edge_index).to(device),
                torch.from_numpy(edge_attr).to(device)).cpu().numpy()
    return list(edge_ids), [float(v) for v in p]


def _by_level(pool, rows: list[dict]) -> dict:
    """按 level 聚合 verdict / score / k_min 分布。"""
    out: dict[str, dict] = {}
    for s, r in zip(pool, rows):
        key = str(s.sufficiency_level)
        d = out.setdefault(key, {"n": 0, "ACCEPT": 0, "WARN": 0, "REJECT": 0,
                                 "score_sum": 0.0, "kmin_sum": 0.0})
        d["n"] += 1
        d[r["verdict"]] = d.get(r["verdict"], 0) + 1
        d["score_sum"] += r["score"]
        d["kmin_sum"] += r["kmin"]
    for k, d in out.items():
        n = d.pop("n")
        d["score_mean"] = round(d.pop("score_sum") / n, 4)
        d["kmin_mean"] = round(d.pop("kmin_sum") / n, 2)
        d["n"] = n
    return dict(sorted(out.items()))


def run_e5(n: int = 0, seed: int = 42, theta_gnn: float = 0.5) -> dict:
    params = _experiment_params()
    pool = (load_processed_samples("hdfs") + load_processed_samples("bgl"))
    if not pool:
        raise SystemExit("[E5] 样本池为空，请先运行 experiments.data.preprocess")
    if n > 0 and n < len(pool):
        rng = random.Random(seed)
        by_key: dict[tuple, list] = {}
        for s in pool:
            by_key.setdefault((s.dataset, s.sufficiency_level), []).append(s)
        picked: list = []
        for k in sorted(by_key):
            rng.shuffle(by_key[k])
            picked.extend(by_key[k][: max(1, n // len(by_key))])
        pool = picked[:n]

    import torch
    from src.gnn.inference import gnn_enhance_graph
    from src.gnn.train import load_trained_gnn
    from src.vrc.certifier import certify

    gnn = load_trained_gnn()
    donors = _cross_type_donors_fn(pool)
    levels = [s.sufficiency_level for s in pool]
    rows = {"C1_B5_pure_vrc": [], "C2_B6_gnn_vrc": []}
    hall_probs: list[float] = []   # 注入幻觉边的 GNN 可疑度
    normal_probs: list[float] = []  # level 0 样本正常边的 GNN 可疑度
    downweighted: list[float] = []  # 被降权边的权重保留比 (new/orig)

    t0 = time.time()
    for i, s in enumerate(pool):
        G = build_evidence_graph_from_sample(
            s, params, inject_hallucination=(s.sufficiency_level == 0),
            donor_contents=donors(s))
        # 边级 GNN 可疑度（level 0 注入样本）
        if s.sufficiency_level == 0:
            eids, probs = _edge_probs(G, gnn)
            hall_ids = {f"{s.sample_id}_hall{k}" for k in range(3)}
            for eid, p in zip(eids, probs):
                (hall_probs if eid in hall_ids else normal_probs).append(p)
        # C1: B5 纯 VRC（三段式判决）
        rep = certify(G, params)
        rows["C1_B5_pure_vrc"].append({
            "verdict": rep.verdict.value, "score": rep.score,
            "kmin": rep.k_min if rep.k_min != float("inf") else 99.0})
        # C2: B6 GNN 降权 + VRC
        G2, report = gnn_enhance_graph(G, gnn, theta_gnn=theta_gnn)
        for se in report:
            if se.original_weight > 0:
                downweighted.append(se.new_weight / se.original_weight)
        rep2 = certify(G2, params)
        rows["C2_B6_gnn_vrc"].append({
            "verdict": rep2.verdict.value, "score": rep2.score,
            "kmin": rep2.k_min if rep2.k_min != float("inf") else 99.0})
        if (i + 1) % 500 == 0:
            print(f"[E5] {i + 1}/{len(pool)} ({time.time() - t0:.0f}s)")

    def _cond(rows_: list[dict]) -> dict:
        preds = ["SUFFICIENT" if r["verdict"] == "ACCEPT" and r["score"] <= THETA_SCORE_HIGH
                 else "INSUFFICIENT" for r in rows_]
        return {
            "hallucination_suppression_rate": hallucination_suppression_rate(preds, levels),
            "correct_pass_rate": correct_pass_rate(preds, levels),
            "verdict_score_kmin_by_level": _by_level(pool, rows_),
        }

    # 边级 AUC（Mann-Whitney 秩统计，含并列修正）与 @0.5 检出
    auc = None
    if hall_probs and normal_probs:
        pos, neg = hall_probs, normal_probs
        n1, n0 = len(pos), len(neg)
        all_v = sorted(set(pos + neg))
        # 并列值取平均秩
        from collections import Counter
        cnt = Counter(pos + neg)
        avg_rank = {}
        acc = 0.0
        for v in all_v:
            r = acc + (cnt[v] + 1) / 2.0
            avg_rank[v] = r
            acc += cnt[v]
        r_sum = sum(avg_rank[v] for v in pos)
        u1 = r_sum - n1 * (n1 + 1) / 2.0
        auc = u1 / (n1 * n0)
    tp = sum(1 for p in hall_probs if p > theta_gnn)
    fn = len(hall_probs) - tp
    fp = sum(1 for p in normal_probs if p > theta_gnn)

    summary = {
        "n_samples": len(pool),
        "level_distribution": _level_stats(pool),
        "params": {**params, "theta_score_high": THETA_SCORE_HIGH,
                   "theta_gnn": theta_gnn},
        "C1_B5_pure_vrc": _cond(rows["C1_B5_pure_vrc"]),
        "C2_B6_gnn_vrc": _cond(rows["C2_B6_gnn_vrc"]),
        "edge_level_gnn": {
            "n_hall_edges": len(hall_probs),
            "n_normal_edges_l0": len(normal_probs),
            "mean_prob_hall": round(sum(hall_probs) / len(hall_probs), 4) if hall_probs else None,
            "mean_prob_normal": round(sum(normal_probs) / len(normal_probs), 4) if normal_probs else None,
            "auc_hall_vs_normal": round(auc, 4) if auc is not None else None,
            "theta": theta_gnn,
            "detection": {"tp": tp, "fp": fp, "fn": fn,
                          "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                          "recall": round(tp / (tp + fn), 4) if tp + fn else None},
        },
        "downweight": {
            "n_edges_downweighted": len(downweighted),
            "mean_keep_ratio": round(sum(downweighted) / len(downweighted), 4)
            if downweighted else None,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    settings.paths.ensure()
    out = settings.paths.results_dir / "e5_gnn_vrc_joint.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[E5] 结果 → {out}")
    return summary


def _level_stats(pool) -> dict:
    stats: dict[int, int] = {}
    for s in pool:
        stats[s.sufficiency_level] = stats.get(s.sufficiency_level, 0) + 1
    return {str(k): v for k, v in sorted(stats.items())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="抽样数（0=全量）")
    ap.add_argument("--theta-gnn", type=float, default=0.5, help="GNN 可疑阈值")
    args = ap.parse_args()
    summary = run_e5(n=args.n, theta_gnn=args.theta_gnn)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
