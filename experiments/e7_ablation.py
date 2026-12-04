"""E7 v2（真实数据版）：模块贡献消融。

数据：真实样本池全量（HDFS+BGL），level 0 注入跨类型借边幻觉（E1 同口径）。
条件（6 组）：
  Full           GNN + VRC + 标定参数 + 三段式判决      （= E1 C4）
  -GNN           VRC + 标定参数 + 三段式                （= E1 C3）
  -VRC           仅 score 健康带 [tau, theta_high] 判决
  -三段式上界    VRC verdict ACCEPT 即 SUFFICIENT（无 score 上界拦截）
  -参数标定      DEFAULT_PARAMS 全链路（构建+VRC）+ 三段式
  -证据模型      naive 基线：支持边数 >= 4 即 SUFFICIENT

指标：HSR / CPR / F1，按 level 的判决分布。
产出文件：outputs/results/e7_ablation.json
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
from config.thresholds import DEFAULT_PARAMS
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.e1_hallucination import _experiment_params
from experiments.metrics import correct_pass_rate, hallucination_suppression_rate
from src.gnn.inference import gnn_enhance_graph
from src.gnn.train import load_trained_gnn
from src.vrc.certifier import certify

THETA_SCORE_HIGH = 0.858
CONDS = ["Full", "minus_GNN", "minus_VRC", "minus_sandwich",
         "minus_param_calib", "minus_evidence_model"]


def _cross_type_donors_fn(pool):
    """幻觉借内容池（与 E1/E2/E5 同逻辑）。"""
    donors_by_type: dict[str, list[str]] = {}
    for s in pool:
        key = f"{s.dataset}:{s.fault_type}"
        for spec in s.evidence_specs:
            if spec[3] == "supports":
                donors_by_type.setdefault(key, []).append(spec[2])

    def _donors(s) -> list[str]:
        same = [v for k, v in donors_by_type.items()
                if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
        other = [v for k, v in donors_by_type.items() if not k.startswith(s.dataset + ":")]
        pick = same if sum(map(len, same)) >= 10 else same + other
        return [c for lst in pick for c in lst]

    return _donors


def _n_supports(G) -> int:
    return sum(1 for _, d in G.graph.nodes(data=True)
               if d.get("kind") == "evidence"
               and getattr(d["data"].relation, "value", d["data"].relation) == "supports")


def run_e7(n: int = 0, seed: int = 42) -> dict:
    params = _experiment_params()
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    if not pool:
        raise SystemExit("[E7] 样本池为空，请先运行 experiments.data.preprocess")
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

    import torch  # noqa: F401  （确保 gnn 推理环境）
    donors = _cross_type_donors_fn(pool)
    levels = [s.sufficiency_level for s in pool]
    tau = params.get("tau", 0.6)
    preds = {c: [] for c in CONDS}

    t0 = time.time()
    for i, s in enumerate(pool):
        G = build_evidence_graph_from_sample(
            s, params, inject_hallucination=(s.sufficiency_level == 0),
            donor_contents=donors(s))
        G2, _ = gnn_enhance_graph(G, load_trained_gnn())
        rep_full = certify(G2, params)
        rep_nognn = certify(G, params)
        G_def = build_evidence_graph_from_sample(
            s, DEFAULT_PARAMS, inject_hallucination=(s.sufficiency_level == 0),
            donor_contents=donors(s))
        rep_def = certify(G_def, DEFAULT_PARAMS)

        score_full = rep_full.score
        score_nognn = rep_nognn.score
        # Full / -GNN：三段式（ACCEPT 且 score <= 上界）
        preds["Full"].append(
            "SUFFICIENT" if rep_full.verdict.value == "ACCEPT"
            and score_full <= THETA_SCORE_HIGH else "INSUFFICIENT")
        preds["minus_GNN"].append(
            "SUFFICIENT" if rep_nognn.verdict.value == "ACCEPT"
            and score_nognn <= THETA_SCORE_HIGH else "INSUFFICIENT")
        # -VRC：仅 score 健康带
        preds["minus_VRC"].append(
            "SUFFICIENT" if tau <= score_full <= THETA_SCORE_HIGH else "INSUFFICIENT")
        # -三段式上界：ACCEPT 即通过
        preds["minus_sandwich"].append(
            "SUFFICIENT" if rep_nognn.verdict.value == "ACCEPT" else "INSUFFICIENT")
        # -参数标定：默认参数全链路 + 三段式
        preds["minus_param_calib"].append(
            "SUFFICIENT" if rep_def.verdict.value == "ACCEPT"
            and rep_def.score <= THETA_SCORE_HIGH else "INSUFFICIENT")
        # -证据模型：naive 支持边数基线
        preds["minus_evidence_model"].append(
            "SUFFICIENT" if _n_supports(G) >= 4 else "INSUFFICIENT")
        if (i + 1) % 500 == 0:
            print(f"[E7] {i + 1}/{len(pool)} ({time.time() - t0:.0f}s)", flush=True)

    def _cond(ps: list[str]) -> dict:
        hsr = hallucination_suppression_rate(ps, levels)
        cpr = correct_pass_rate(ps, levels)
        by_level = {}
        for lv in sorted(set(levels)):
            idx = [j for j, l in enumerate(levels) if l == lv]
            n_suff = sum(1 for j in idx if ps[j] == "SUFFICIENT")
            by_level[str(lv)] = {"n": len(idx), "n_sufficient": n_suff}
        return {"hsr": round(hsr, 4), "cpr": round(cpr, 4),
                "f1": round(2 * hsr * cpr / (hsr + cpr), 4) if (hsr + cpr) else 0.0,
                "sufficient_by_level": by_level}

    summary = {
        "n_samples": len(pool),
        "protocol": "真实样本池全量；E1 同口径幻觉注入；三段式上界 0.858（E2 标定）",
        "params": {**params, "theta_score_high": THETA_SCORE_HIGH},
        "conditions": {c: _cond(preds[c]) for c in CONDS},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    settings.paths.ensure()
    out = settings.paths.results_dir / "e7_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[E7] 结果 → {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="抽样数（0=全量）")
    args = ap.parse_args()
    print(json.dumps(run_e7(n=args.n), ensure_ascii=False, indent=2))
