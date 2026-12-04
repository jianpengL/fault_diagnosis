"""论文图表生成：从 outputs/results/*.json 出图（不重跑实验）。

产出（outputs/figures/，dpi=300，PNG）：
  fig_e1_conditions.png    E1 分块条件 HSR/CPR/F1
  fig_e2_signals.png       E2 信号 AUC + k_min×level 热力图
  fig_e2_sandwich.png      E2 三段式健康带 + confidence 悬崖
  fig_e3_pollution.png     E3 污染率 vs P/R/F1
  fig_e4_ablation.png      E4 特征消融 + 分层评估
  fig_e5_gnn_vrc.png       E5 GNN+VRC 对比 + 边级可疑度
  fig_e6_params.png        E6 参数优化 ρ/Brier
  fig_e7_ablation.png      E7 模块消融
  fig_e9_cross_domain.png  E9 域结构 + 迁移矩阵

用法：python -m experiments.plot_results
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.settings import settings

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

RES = settings.paths.results_dir
FIG = settings.paths.figures_dir
FIG.mkdir(parents=True, exist_ok=True)

C_HSR, C_CPR, C_F1 = "#d62728", "#1f77b4", "#2ca02c"
PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3"]


def _load(name: str) -> dict:
    p = RES / name
    if not p.exists():
        raise SystemExit(f"[plot] 缺少结果文件 {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _grouped_bars(ax, labels, series: dict[str, list[float]], width=0.26,
                  colors=None, ylabel="比率", ylim=(0, 1.05), annotate=True):
    n = len(labels)
    xs = np.arange(n)
    k = len(series)
    for i, (name, vals) in enumerate(series.items()):
        off = (i - (k - 1) / 2) * width
        color = (colors or {}).get(name)
        bars = ax.bar(xs + off, vals, width, label=name, color=color)
        if annotate:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7, rotation=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=8.5, ncol=k)


# ---------------- E1 ----------------
def plot_e1():
    d = _load("e1_hallucination.json")
    conds = d["conditions"]
    order = ["C1_B2", "C2_B4", "C3_B5", "C4_B6"]
    names = {"C1_B2": "C1 无VRC", "C2_B4": "C2 B4", "C3_B5": "C3 纯VRC",
             "C4_B6": "C4 GNN+VRC"}
    labels = [names[c] for c in order]
    hsr = [conds[c]["hallucination_suppression_rate"] for c in order]
    cpr = [conds[c]["correct_pass_rate"] for c in order]
    f1 = [2 * a * b / (a + b) if a + b else 0 for a, b in zip(hsr, cpr)]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    _grouped_bars(ax, labels, {"HSR 幻觉抑制率": hsr, "CPR 正确通过率": cpr, "F1": f1},
                  colors={"HSR 幻觉抑制率": C_HSR, "CPR 正确通过率": C_CPR, "F1": C_F1})
    ax.set_title(f"E1 分块条件幻觉防护（n={d['n_samples']}）")
    fig.savefig(FIG / "fig_e1_conditions.png")
    plt.close(fig)
    print("[plot] fig_e1_conditions.png")


# ---------------- E2 ----------------
def plot_e2_signals():
    d = _load("e2_threshold.json")
    auc = d["signal_auc"]
    order = ["score", "confidence", "k_min"]
    zh = {"score": "SufficiencyScore", "confidence": "VRC 置信度", "k_min": "k_min"}
    vals = [auc[k] for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    bars = ax.bar([zh[k] for k in order], vals, color=PALETTE[:3], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.axhline(0.5, ls="--", c="gray", lw=1, label="随机基线 AUC=0.5")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("AUC（幻觉=正类）")
    ax.set_title("(a) 判决信号分辨力")
    ax.legend(frameon=False, fontsize=8)

    # k_min × level 热力图
    ax = axes[1]
    heat = d["kmin_level_heatmap"]
    kmins = sorted({int(k.split(",")[0].strip("(")) for k in heat})
    levels = sorted({int(k.split(",")[1].strip(")")) for k in heat})
    mat = np.zeros((len(kmins), len(levels)))
    for key, cnt in heat.items():
        k_s, lv_s = key.strip("()").split(",")
        mat[kmins.index(int(k_s)), levels.index(int(lv_s))] = cnt
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"L{l}" for l in levels])
    ax.set_yticks(range(len(kmins)))
    ax.set_yticklabels([f"k={k}" if k >= 0 else "k=inf" for k in kmins])
    for i in range(len(kmins)):
        for j in range(len(levels)):
            if mat[i, j] > 0:
                ax.text(j, i, int(mat[i, j]), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() * 0.55 else "black",
                        fontsize=8)
    ax.set_title("(b) k_min × 充分性等级 样本分布")
    ax.set_xlabel("充分性等级")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e2_signals.png")
    plt.close(fig)
    print("[plot] fig_e2_signals.png")


def plot_e2_sandwich():
    d = _load("e2_threshold.json")
    sw = d["sandwich_curve"]
    tc = d["theta_conf_curve"]
    op = d["operating_point"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    x = [c["theta_score_high"] for c in sw]
    ax.plot(x, [c["hsr"] for c in sw], "o-", color=C_HSR, label="HSR", ms=4)
    ax.plot(x, [c["cpr"] for c in sw], "s-", color=C_CPR, label="CPR", ms=4)
    ax.plot(x, [c["f1"] for c in sw], "^--", color=C_F1, label="F1", ms=4)
    ax.axvline(op["theta_score_high"], ls=":", c="gray")
    ax.annotate(f"标定最优 θ_high={op['theta_score_high']}\nF1={op['f1']:.3f}",
                xy=(op["theta_score_high"], op["f1"]),
                xytext=(op["theta_score_high"] - 0.021, 0.35),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("score 健康带上界 θ_high")
    ax.set_ylabel("比率")
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("(a) 三段式：score 上界扫描")
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    x2 = [c["theta_conf"] for c in tc]
    ax.plot(x2, [c["hsr"] for c in tc], "o-", color=C_HSR, label="HSR", ms=3.5)
    ax.plot(x2, [c["cpr"] for c in tc], "s-", color=C_CPR, label="CPR", ms=3.5)
    ax.plot(x2, [c["f1"] for c in tc], "^--", color=C_F1, label="F1", ms=3.5)
    ax.set_xlabel("θ_conf（纯置信判决）")
    ax.set_ylabel("比率")
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("(b) VRC 置信悬崖（单信号失效）")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e2_sandwich.png")
    plt.close(fig)
    print("[plot] fig_e2_sandwich.png")


# ---------------- E3 ----------------
def plot_e3():
    d = _load("e3_critical_edge.json")
    rates = sorted(d["results"].keys(), key=lambda r: int(r.rstrip("%")))
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    xs = [r for r in rates]
    for key, color, marker, label in (("precision", "#8172b3", "o", "精确率 P"),
                                      ("recall", "#55a868", "s", "召回率 R"),
                                      ("f1", "#c44e52", "^", "F1")):
        ax.plot(xs, [d["results"][r][key] for r in rates], marker=marker,
                color=color, label=label, lw=1.6)
    for r, v in zip(rates, [d["results"][r]["recall"] for r in rates]):
        ax.annotate(f"{v:.2f}", (r, v), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8)
    ax.set_ylim(-0.03, 1.1)
    ax.set_xlabel("FP 污染率")
    ax.set_ylabel("指标值")
    ax.set_title(f"E3 关键边识别（n={d['results'][rates[0]]['n_samples']}/档）")
    ax.legend(frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.savefig(FIG / "fig_e3_pollution.png")
    plt.close(fig)
    print("[plot] fig_e3_pollution.png")


# ---------------- E4 ----------------
def plot_e4():
    abl = _load("e4_feature_ablation.json")["results"]
    gnn = _load("e4_gnn_detection.json")
    base_key = "full(对照)"
    base_f1 = abl[base_key]["f1"]

    order = sorted([k for k in abl if k != base_key],
                   key=lambda k: abl[k]["f1"])
    order = [base_key] + order
    names = [k.replace("(对照)", " (对照)").replace("-", "−") for k in order]
    f1s = [abl[k]["f1"] for k in order]
    deltas = [abl[k]["f1"] - base_f1 for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    colors = ["#55a868" if d >= -0.01 else "#c44e52" for d in deltas]
    y = np.arange(len(order))
    ax.barh(y, f1s, color=colors)
    for yi, (f, dd) in enumerate(zip(f1s, deltas)):
        ax.text(f - 0.02, yi, f"{f:.3f}", va="center", ha="right",
                color="white", fontsize=8)
        if abs(dd) > 0.01:
            ax.text(f + 0.01, yi, f"Δ{dd:+.3f}", va="center", fontsize=8,
                    color="#c44e52" if dd < 0 else "#55a868")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1")
    ax.set_title("(a) 特征消融（fold0）")

    ax = axes[1]
    strat = gnn["E4_Stratified_Eval"]
    sk = ["l2_normal", "l2_fp", "l2_fn", "l2_fa"]
    zh = {"l2_normal": "normal", "l2_fp": "FP", "l2_fn": "FN", "l2_fa": "FA(借边)"}
    vals = [strat[k]["correct_rate"] * 100 for k in sk]
    bars = ax.bar([zh[k] for k in sk], vals,
                  color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"], width=0.55)
    for b, v, k in zip(bars, vals, sk):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5,
                f"{v:.1f}%\n(n={strat[k]['edges']})", ha="center",
                va="bottom", fontsize=7.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("边判定正确率 (%)")
    ax.set_title("(b) 分层评估：GNN 能力边界")
    fig.tight_layout()
    fig.savefig(FIG / "fig_e4_ablation.png")
    plt.close(fig)
    print("[plot] fig_e4_ablation.png")


# ---------------- E5 ----------------
def plot_e5():
    d = _load("e5_gnn_vrc_joint.json")
    c1, c2 = d["C1_B5_pure_vrc"], d["C2_B6_gnn_vrc"]
    edge = d["edge_level_gnn"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    _grouped_bars(ax, ["C1 纯VRC", "C2 GNN+VRC"],
                  {"HSR": [c1["hallucination_suppression_rate"], c2["hallucination_suppression_rate"]],
                   "CPR": [c1["correct_pass_rate"], c2["correct_pass_rate"]]},
                  colors={"HSR": C_HSR, "CPR": C_CPR})
    ax.set_title(f"(a) 样本级判决（n={d['n_samples']}）")
    ax.set_ylim(0, 1.15)

    ax = axes[1]
    bars = ax.bar(["注入幻觉边", "正常边"],
                  [edge["mean_prob_hall"], edge["mean_prob_normal"]],
                  color=["#c44e52", "#4c72b0"], width=0.5)
    for b, v in zip(bars, [edge["mean_prob_hall"], edge["mean_prob_normal"]]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.axhline(edge["theta"], ls="--", c="gray", lw=1)
    ax.text(1.42, edge["theta"] + 0.015, f"降权阈值 θ={edge['theta']}",
            ha="right", fontsize=8, color="gray")
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("GNN 平均可疑度")
    det = edge["detection"]
    ax.set_title(f"(b) 边级可疑度（AUC={edge['auc_hall_vs_normal']:.3f}，"
                 f"θ 下召回={det['recall']:.3f}）")
    fig.tight_layout()
    fig.savefig(FIG / "fig_e5_gnn_vrc.png")
    plt.close(fig)
    print("[plot] fig_e5_gnn_vrc.png")


# ---------------- E6 ----------------
def plot_e6():
    d = _load("e6_param_optimization.json")
    c1, c2 = d["C1_default_params"], d["C2_optimized_params"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for ax, key, ylabel, better, ref in (
            (axes[0], "spearman_rho", "Spearman ρ", "high", 0.7784),
            (axes[1], "brier", "Brier（越低越好）", "low", None)):
        vals = [c1[key], c2[key]]
        bars = ax.bar(["默认参数", "BO 优化参数"], vals,
                      color=["#8c8c8c", "#4c72b0"], width=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=9)
        if ref is not None:
            ax.axhline(ref, ls="--", c="gray", lw=1)
            ax.text(0.5, ref, "T5 1600 子集默认参数参考", ha="center",
                    va="bottom", fontsize=7.5, color="gray")
        ax.set_ylabel(ylabel)
        lo = min(vals) * 0.9
        ax.set_ylim(lo, max(vals) * 1.12)
    axes[0].set_title(f"(a) 等级单调性（增益 +{d['rho_gain']:.3f}）")
    axes[1].set_title("(b) 概率校准")
    fig.tight_layout()
    fig.savefig(FIG / "fig_e6_params.png")
    plt.close(fig)
    print("[plot] fig_e6_params.png")


# ---------------- E7 ----------------
def plot_e7():
    d = _load("e7_ablation.json")
    conds = d["conditions"]
    order = ["Full", "minus_GNN", "minus_VRC", "minus_sandwich",
             "minus_param_calib", "minus_evidence_model"]
    zh = {"Full": "完整系统", "minus_GNN": "−GNN", "minus_VRC": "−VRC",
          "minus_sandwich": "−三段式上界", "minus_param_calib": "−参数标定",
          "minus_evidence_model": "−证据模型\n(边数基线)"}
    labels = [zh[c] for c in order]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    _grouped_bars(ax, labels,
                  {"HSR": [conds[c]["hsr"] for c in order],
                   "CPR": [conds[c]["cpr"] for c in order],
                   "F1": [conds[c]["f1"] for c in order]},
                  colors={"HSR": C_HSR, "CPR": C_CPR, "F1": C_F1})
    ax.set_ylim(0, 1.18)
    ax.set_title(f"E7 模块消融（n={d['n_samples']}）")
    fig.savefig(FIG / "fig_e7_ablation.png")
    plt.close(fig)
    print("[plot] fig_e7_ablation.png")


# ---------------- E8 ----------------
def plot_e8():
    d = _load("e8_comprehensive_rl.json")
    b = d["baselines"]
    order = ["B1", "B2", "B3", "B4", "B5", "B6", "B6_norm"]
    zh = {"B1": "B1 原生ReAct", "B2": "B2 Self-Reflect", "B3": "B3 ReAct+RAG",
          "B4": "B4 本文-Score", "B5": "B5 本文-VRC", "B6": "B6 本文-完整",
          "B6_norm": "B6-norm（E9b判决）"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2),
                             gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    _grouped_bars(ax, [zh[c] for c in order],
                  {"HSR": [b[c]["hsr"] for c in order],
                   "CPR": [b[c]["cpr"] for c in order],
                   "F1": [b[c]["f1"] for c in order]},
                  colors={"HSR": C_HSR, "CPR": C_CPR, "F1": C_F1})
    ax.set_ylim(0, 1.18)
    ax.set_title(f"(a) B1–B6 + B6-norm 端到端对比（n={d['n_samples_b']}，样本驱动工具环境）")

    ax = axes[1]
    hist_path = settings.paths.models_dir / "rl_train_history.json"
    if hist_path.exists():
        h = json.loads(hist_path.read_text(encoding="utf-8"))["history"]["mean_reward"]
        ax.plot(range(1, len(h) + 1), h, "o-", color="#4c72b0", ms=3.5)
        ax.set_xlabel("GRPO epoch")
        ax.set_ylabel("组内平均奖励")
        rt = d.get("rl_training", {})
        ax.set_title(f"(b) GRPO 训练曲线（reward "
                     f"{rt.get('mean_reward_first', h[0]):.2f} → "
                     f"{rt.get('mean_reward_last', h[-1]):.2f}）")
    else:
        ax.text(0.5, 0.5, "无训练历史", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(FIG / "fig_e8_baselines.png")
    plt.close(fig)
    print("[plot] fig_e8_baselines.png")


# ---------------- E9 ----------------
def plot_e9():
    d = _load("e9_cross_dataset.json")
    st = d["domain_score_structure"]
    res = d["results"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for i, (ds, zh) in enumerate((("hdfs", "HDFS"), ("bgl", "BGL"))):
        for j, (cat, color) in enumerate((("hall", "#c44e52"), ("true", "#4c72b0"))):
            p10, p50, p90 = st[ds][f"{cat}_score_p10_50_90"]
            xpos = i * 0.8 + (j - 0.5) * 0.28
            ax.plot([xpos, xpos], [p10, p90], color=color, lw=5, solid_capstyle="butt")
            ax.plot(xpos, p50, "o", color="white", mec=color, mew=1.5, ms=7)
    ax.set_xticks([0 - 0.0, 0.8])
    ax.set_xticklabels(["HDFS 域", "BGL 域"])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#c44e52", label="幻觉图 score（p10–p90）"),
                       Patch(color="#4c72b0", label="真充分图 score（p10–p90）")],
              frameon=False, fontsize=8, loc="lower left")
    ax.set_ylabel("SufficiencyScore")
    ax.set_ylim(0.80, 0.98)
    ax.set_title("(a) 域间 score 分布与方向反转")

    ax = axes[1]
    mat = np.array([[res["A_to_A"]["f1"], res["A_to_B"]["f1"]],
                    [res["B_to_A"]["f1"], res["B_to_B"]["f1"]]])
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["评估 HDFS", "评估 BGL"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["HDFS 标定", "BGL 标定"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"F1={mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=9, color="black")
    ax.set_title("(b) 阈值迁移矩阵")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e9_cross_domain.png")
    plt.close(fig)
    print("[plot] fig_e9_cross_domain.png")


# ---------------- E9b（score 归一化改进） ----------------
def plot_e9b():
    d = _load("e9b_score_norm.json")
    dist = d["norm_distribution_by_level"]
    vr = d["variants"]["ratio"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    colors = {"hdfs": "#4c72b0", "bgl": "#55a868"}
    for k, ds in enumerate(("hdfs", "bgl")):
        offs = k * 0.34 - 0.14
        for j, lv in enumerate((0, 1, 2, 3)):
            entry = dist[ds].get(f"L{lv}")
            if not entry:
                continue
            p10, p50, p90 = entry["p10_50_90"]
            x = j + offs
            ax.plot([x, x], [p10, p90], color=colors[ds], lw=5,
                    solid_capstyle="butt")
            ax.plot(x, p50, "o", color="white", mec=colors[ds], mew=1.5, ms=6)
    ax.axhline(vr["midpoints"]["hdfs"], color="#c44e52", ls="--", lw=1.2)
    ax.text(3.35, vr["midpoints"]["hdfs"] + 0.008,
            f"中点标定 θ≈{vr['midpoints']['hdfs']}", color="#c44e52",
            fontsize=8, ha="right")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["L0 幻觉", "L1", "L2", "L3"])
    ax.set_ylabel("支持边占比 norm")
    ax.set_ylim(0.4, 0.95)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors["hdfs"], label="HDFS（p10–p90）"),
                       Patch(color=colors["bgl"], label="BGL（p10–p90）")],
              frameon=False, fontsize=8, loc="lower right")
    ax.set_title("(a) 归一化指标跨域单调序恢复")

    ax = axes[1]
    e9 = _load("e9_cross_dataset.json")
    mat = np.array([[vr["results"]["A_to_A"]["f1"], vr["results"]["A_to_B"]["f1"]],
                    [vr["results"]["B_to_A"]["f1"], vr["results"]["B_to_B"]["f1"]]])
    mat0 = np.array([[e9["results"]["A_to_A"]["f1"], e9["results"]["A_to_B"]["f1"]],
                     [e9["results"]["B_to_A"]["f1"], e9["results"]["B_to_B"]["f1"]]])
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["评估 HDFS", "评估 BGL"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["HDFS 标定", "BGL 标定"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"norm {mat[i, j]:.2f}\n(原 {mat0[i, j]:.2f})",
                    ha="center", va="center", fontsize=9, color="black")
    ax.set_title("(b) 中点标定迁移矩阵（对照原 score）")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e9b_score_norm.png")
    plt.close(fig)
    print("[plot] fig_e9b_score_norm.png")


def main() -> None:
    print(f"[plot] 结果目录 {RES}\n[plot] 图表目录 {FIG}")
    plot_e1()
    plot_e2_signals()
    plot_e2_sandwich()
    plot_e3()
    plot_e4()
    plot_e5()
    plot_e6()
    plot_e7()
    plot_e8()
    plot_e9()
    plot_e9b()


if __name__ == "__main__":
    main()
