"""E2 v2（真实数据版）：k_min 阈值分析与判决信号全景。

数据：真实样本池全量（HDFS+BGL），level 0 注入跨类型借边幻觉（E1 同口径）。
参数：T5 证据权重 + T6 VRC 阈值 + E2 score 健康带上界 0.858（三段式判决）。

产出：
  (1) k_min × 充分性等级热力图（含 k_min=-1 即无矛盾边的样本）
  (2) 判决信号 AUC 全景：score / confidence / k_min（幻觉=正类）
  (3) theta_conf 扫描（HSM-CPR 权衡）+ 三段式 score 上界扫描
  (4) 当前标定工作点的联合判决指标

产出文件：outputs/results/e2_threshold.json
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

import numpy as np

from config.settings import settings
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.e1_hallucination import _experiment_params
from experiments.metrics import correct_pass_rate, hallucination_suppression_rate
from src.vrc.certifier import certify

# E2 标定的 score 健康带上界（三段式判决，与 E1 一致）
THETA_SCORE_HIGH = 0.858


def _cross_type_donors_fn(pool):
    """幻觉借内容池（与 E1/E5 同逻辑）。"""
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


def _f1(hsr: float, cpr: float) -> float:
    return 2 * hsr * cpr / (hsr + cpr) if (hsr + cpr) else 0.0


def run_e2(n: int = 0, seed: int = 42) -> dict:
    params = _experiment_params()
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    if not pool:
        raise SystemExit("[E2] 样本池为空，请先运行 experiments.data.preprocess")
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

    donors = _cross_type_donors_fn(pool)
    levels = [s.sufficiency_level for s in pool]
    rows: list[dict] = []

    t0 = time.time()
    for i, s in enumerate(pool):
        G = build_evidence_graph_from_sample(
            s, params, inject_hallucination=(s.sufficiency_level == 0),
            donor_contents=donors(s))
        rep = certify(G, params)
        k = float(rep.k_min)
        rows.append({
            "level": int(s.sufficiency_level),
            "score": float(rep.score),
            "k_min": int(k) if np.isfinite(k) else -1,
            "confidence": float(rep.confidence),
        })
        if (i + 1) % 1000 == 0:
            print(f"[E2] {i + 1}/{len(pool)} ({time.time() - t0:.0f}s)", flush=True)

    score_a = np.array([r["score"] for r in rows])
    conf_a = np.array([r["confidence"] for r in rows])
    k_a = np.array([r["k_min"] for r in rows], dtype=float)
    lv_a = np.array([r["level"] for r in rows])
    is_pos = lv_a == 0  # 幻觉 = 正类

    # ---- 信号 AUC（sklearn 可用；score 高→可疑，confidence/k_min 低→可疑取负向）
    signals: dict[str, float] = {}
    try:
        from sklearn.metrics import roc_auc_score
        for name, vals, higher in (("score", score_a, True),
                                   ("confidence", conf_a, False),
                                   ("k_min", k_a, False)):
            x = vals if higher else -vals
            signals[name] = round(float(
                roc_auc_score(is_pos.astype(int), x)), 4)
    except ImportError:
        signals = {"error": "sklearn 不可用"}

    # ---- k_min × level 热力图（-1 = 无矛盾边，k_min=inf）
    heat: dict[str, int] = {}
    for r in rows:
        key = f"({r['k_min']},{r['level']})"
        heat[key] = heat.get(key, 0) + 1

    # ---- theta_conf 扫描（纯置信判决：SUFFICIENT iff conf >= th）
    curve = []
    for th in (0.80, 0.85, 0.88, 0.90, 0.902, 0.904, 0.905, 0.906, 0.91, 0.93, 0.95):
        preds = ["SUFFICIENT" if c >= th else "INSUFFICIENT" for c in conf_a]
        hsr = hallucination_suppression_rate(preds, levels)
        cpr = correct_pass_rate(preds, levels)
        curve.append({"theta_conf": th, "hsr": round(hsr, 4),
                      "cpr": round(cpr, 4), "f1": round(_f1(hsr, cpr), 4)})

    # ---- 三段式 score 上界扫描（score 过高 = 疑似幻觉堆分）
    sandwich = []
    for th_high in (0.845, 0.850, 0.855, 0.858, 0.860, 0.862, 0.865, 0.87):
        preds = ["INSUFFICIENT" if s > th_high else "SUFFICIENT" for s in score_a]
        hsr = hallucination_suppression_rate(preds, levels)
        cpr = correct_pass_rate(preds, levels)
        sandwich.append({"theta_score_high": th_high, "hsr": round(hsr, 4),
                         "cpr": round(cpr, 4), "f1": round(_f1(hsr, cpr), 4)})

    # ---- 当前标定工作点：conf>=theta_conf 且 tau<=score<=theta_score_high
    tau = params.get("tau", 0.6)
    preds_op = ["SUFFICIENT" if (c >= params.get("theta_conf", 0.905)
                                 and tau <= s <= THETA_SCORE_HIGH) else "INSUFFICIENT"
                for c, s in zip(conf_a, score_a)]
    op_hsr = hallucination_suppression_rate(preds_op, levels)
    op_cpr = correct_pass_rate(preds_op, levels)

    summary = {
        "n_samples": len(pool),
        "level_distribution": {str(l): int((lv_a == l).sum()) for l in sorted(set(lv_a))},
        "params": {**params, "theta_score_high": THETA_SCORE_HIGH},
        "kmin_level_heatmap": dict(sorted(heat.items())),
        "kmin_distribution": {str(int(k)): int((k_a == k).sum())
                              for k in sorted(set(k_a))},
        "signal_auc": signals,
        "theta_conf_curve": curve,
        "sandwich_curve": sandwich,
        "operating_point": {
            "theta_conf": params.get("theta_conf", 0.905),
            "tau": tau, "theta_score_high": THETA_SCORE_HIGH,
            "hsr": round(op_hsr, 4), "cpr": round(op_cpr, 4),
            "f1": round(_f1(op_hsr, op_cpr), 4),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    settings.paths.ensure()
    out = settings.paths.results_dir / "e2_threshold.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[E2] 结果 → {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="抽样数（0=全量）")
    args = ap.parse_args()
    print(json.dumps(run_e2(n=args.n), ensure_ascii=False, indent=2))
