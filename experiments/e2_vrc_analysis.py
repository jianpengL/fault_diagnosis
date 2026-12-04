"""E2：VRC 机制分析——k_min 阈值、置信悬崖与删除轨迹 ROC。

三个分析维度（对应论文 §实验）：
  1. 判决信号全景：score / k_min / confidence 在 level 0（幻觉注入）
     与 level 3（真充分）上的分布与 AUC——诚实量化各信号的分辨力
  2. 删除轨迹特征：scores_trace 的斜率/首步降幅能否区分
     "少数高权重伪造边"（幻觉）与"多边支撑"（真充分）
  3. HSR-CPR 权衡曲线：theta_conf 扫描（fail-safe 工作点可视化）

产出：
  outputs/results/e2_vrc_analysis.json
  outputs/figures/e2_roc_curves.png
  outputs/figures/e2_threshold_tradeoff.png
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, ".")

import numpy as np

from config.settings import settings
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.e1_hallucination import _experiment_params
from experiments.metrics import (
    correct_pass_rate, hallucination_suppression_rate,
)
from src.vrc.certifier import certify

FIG_KW = dict(font=dict(family="Microsoft YaHei", size=11),
              width=760, height=520)


def trace_features(trace: list[float]) -> dict:
    """从删除轨迹提取连续特征（SUFFICIENT 样本才有轨迹）。"""
    if not trace or len(trace) < 2:
        return {}
    arr = np.array(trace)
    steps = max(len(arr) - 1, 1)
    return {
        "slope": float((arr[0] - arr[-1]) / steps),          # 平均每步降幅
        "first_drop": float(arr[0] - arr[1]),                # 首步降幅
        "final": float(arr[-1]),
        "rel_slope": float((arr[0] - arr[-1]) / steps / max(arr[0], 1e-6)),
    }


def main() -> None:
    params = _experiment_params()
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    levels = np.array([s.sufficiency_level for s in pool])

    donors_by_type: dict[str, list[str]] = {}
    for s in pool:
        key = f"{s.dataset}:{s.fault_type}"
        donors_by_type.setdefault(key, [])
        for spec in s.evidence_specs:
            if spec[3] == "supports":
                donors_by_type[key].append(spec[2])

    def _cross_type(s) -> list[str]:
        same = [v for k, v in donors_by_type.items()
                if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
        other = [v for k, v in donors_by_type.items()
                 if not k.startswith(s.dataset + ":")]
        pick = same if sum(map(len, same)) >= 10 else same + other
        return [c for lst in pick for c in lst]

    rows: list[dict] = []
    t0 = time.time()
    for i, s in enumerate(pool):
        G = build_evidence_graph_from_sample(
            s, params, inject_hallucination=(s.sufficiency_level == 0),
            donor_contents=_cross_type(s))
        rep = certify(G, params)
        k = float(rep.k_min)
        row = {
            "level": int(s.sufficiency_level),
            "dataset": s.dataset,
            "score": float(rep.score),
            "k_min": int(k) if np.isfinite(k) else -1,
            "confidence": float(rep.confidence),
            "n_supports": int(sum(
                1 for u, d in G.graph.nodes(data=True)
                if d.get("kind") == "evidence"
                and getattr(d["data"].relation, "value", d["data"].relation) == "supports")),
            **trace_features(rep.scores_trace),
        }
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"[E2] {i + 1}/{len(pool)} ({time.time() - t0:.0f}s)", flush=True)

    score_a = np.array([r["score"] for r in rows])
    conf_a = np.array([r["confidence"] for r in rows])
    k_a = np.array([r["k_min"] for r in rows])
    lv = np.array([r["level"] for r in rows])
    is_pos = lv == 0                     # 幻觉=正类

    # ---- 1. 信号 AUC 全景（幻觉=正类；k_min/conf 低值可疑，取负方向）
    try:
        from sklearn.metrics import roc_auc_score, roc_curve
        has_sk = True
    except ImportError:
        has_sk = False

    def auc_safe(vals: np.ndarray, pos_mask: np.ndarray,
                 higher_suspicious: bool) -> float:
        if not has_sk or len(set(vals[pos_mask])) < 2:
            return float("nan")
        x = vals if higher_suspicious else -vals
        return float(roc_auc_score(pos_mask.astype(int), x))

    signals = {
        "score(高→可疑)": auc_safe(score_a, is_pos, True),
        "confidence(低→可疑)": auc_safe(conf_a, is_pos, False),
        "k_min(低→可疑)": auc_safe(k_a.astype(float), is_pos, False),
    }
    for feat in ("slope", "first_drop", "rel_slope"):
        vals = np.array([r.get(feat, np.nan) for r in rows])
        ok = ~np.isnan(vals)
        if ok.sum() > 100:
            signals[f"轨迹{feat}(高→可疑)"] = auc_safe(vals[ok], is_pos[ok], True)

    dist = {}
    for name, mask in (("level0", lv == 0), ("level3", lv == 3)):
        dist[name] = {
            "n": int(mask.sum()),
            "score": [float(np.percentile(score_a[mask], q)) for q in (10, 50, 90)],
            "confidence": [float(np.percentile(conf_a[mask], q)) for q in (10, 50, 90)],
        }

    # ---- 2. HSR-CPR 权衡曲线（theta_conf 扫描）
    curve = []
    preds_by_theta: dict[float, list[str]] = {}
    for th in (0.85, 0.88, 0.90, 0.902, 0.904, 0.905, 0.91, 0.93, 0.95, 0.97):
        preds = ["SUFFICIENT" if c >= th else "INSUFFICIENT" for c in conf_a]
        preds_by_theta[th] = preds
        curve.append({
            "theta_conf": th,
            "hsr": hallucination_suppression_rate(preds, levels.tolist()),
            "cpr": correct_pass_rate(preds, levels.tolist()),
        })

    # ---- 2b. 三段式判决：score 过高 = 疑似幻觉堆分（关键新发现）
    # 健康带 [tau, theta_high]：低于 tau 证据不足，高于上界疑似幻觉。
    # E2 发现 score 区分幻觉 AUC=0.963（幻觉注入把 score 拉出健康带上界）。
    sandwich = []
    for th_high in (0.845, 0.850, 0.855, 0.858, 0.860, 0.862, 0.865, 0.87):
        preds = ["INSUFFICIENT" if s > th_high else "SUFFICIENT" for s in score_a]
        sandwich.append({
            "theta_score_high": th_high,
            "hsr": hallucination_suppression_rate(preds, levels.tolist()),
            "cpr": correct_pass_rate(preds, levels.tolist()),
        })

    # ---- 3. 画图
    figs_dir = settings.paths.figures_dir
    figs_dir.mkdir(parents=True, exist_ok=True)
    try:
        import plotly.graph_objects as go
        # ROC：取有连续取值的信号
        roc_data = {}
        for feat, higher in (("score", True), ("slope", True), ("first_drop", True)):
            vals = np.array([r.get(feat, np.nan) for r in rows])
            ok = ~np.isnan(vals)
            if has_sk and ok.sum() > 100 and len(set(vals[ok][is_pos[ok]])) > 1:
                x = vals[ok] if higher else -vals[ok]
                fpr_, tpr_, _ = roc_curve(is_pos[ok].astype(int), x)
                roc_data[feat] = {
                    "fpr": [round(v, 4) for v in fpr_],
                    "tpr": [round(v, 4) for v in tpr_],
                    "auc": float(roc_auc_score(is_pos[ok].astype(int), x)),
                }
        fig = go.Figure()
        palette = ["#636EFA", "#EF553B", "#00CC96"]
        for (name, d), color in zip(roc_data.items(), palette):
            fig.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines",
                                     name=f"{name} (AUC={d['auc']:.3f})",
                                     line=dict(color=color)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 name="随机基线", line=dict(dash="dash", color="gray")))
        fig.update_layout(title="E2 幻觉检测 ROC：VRC 判决信号分辨力（level 0 vs level 3）",
                          xaxis_title="假阳性率", yaxis_title="真阳性率",
                          template="plotly_white", **FIG_KW)
        fig.write_image(figs_dir / "e2_roc_curves.png", scale=2)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=[c["theta_conf"] for c in curve],
                                  y=[c["hsr"] for c in curve],
                                  mode="lines+markers", name="幻觉抑制率 HSR",
                                  line=dict(color="#EF553B")))
        fig2.add_trace(go.Scatter(x=[c["theta_conf"] for c in curve],
                                  y=[c["cpr"] for c in curve],
                                  mode="lines+markers", name="正确通过率 CPR",
                                  line=dict(color="#636EFA")))
        fig2.add_vline(x=0.905, line_dash="dot",
                       annotation_text="工作点 0.905")
        fig2.update_layout(title="E2 置信阈值权衡：HSR-CPR（fail-safe 工作点）",
                           xaxis_title="theta_conf", yaxis_title="比率",
                           template="plotly_white", **FIG_KW)
        fig2.write_image(figs_dir / "e2_threshold_tradeoff.png", scale=2)
        print(f"[E2] 图表 → {figs_dir / 'e2_roc_curves.png'}, "
              f"{figs_dir / 'e2_threshold_tradeoff.png'}")
    except Exception as e:
        print(f"[E2][警告] 画图失败({type(e).__name__}: {e})，JSON 仍产出")

    out = {
        "n_samples": len(rows),
        "signal_auc": signals,
        "distributions": dist,
        "threshold_curve": curve,
        "sandwich_curve": sandwich,
        "roc_data_available": bool(has_sk),
        "params": {"theta_conf": params.get("theta_conf"), "tau": params.get("tau")},
    }
    out_path = settings.paths.results_dir / "e2_vrc_analysis.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[E2] 结果 → {out_path}")
    print(f"[E2] 信号 AUC：{json.dumps(signals, ensure_ascii=False)}")
    print("[E2] 三段式判决（score 上界）扫描：")
    for c in sandwich:
        print(f"  score>{c['theta_score_high']:.3f} 拒  HSR={c['hsr']:.3f}  "
              f"CPR={c['cpr']:.3f}")
    for c in curve:
        print(f"  theta={c['theta_conf']:.3f}  HSR={c['hsr']:.3f}  CPR={c['cpr']:.3f}")


if __name__ == "__main__":
    main()
