"""论文第 3.1 节：系统总架构图（黑白友好，矢量感布局）。

产出：outputs/figures/fig_architecture.png
用法：python -m experiments.plot_architecture
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FIG = None


def _box(ax, x0, y0, x1, y1, fill="#F2F2F2", edge="#333333", lw=1.4,
         dashed=False, radius=0.12):
    p = FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=lw,
        linestyle=(0, (5, 3)) if dashed else "solid", zorder=2)
    ax.add_patch(p)


def _arrow(ax, x0, y0, x1, y1, label=None, lab_dy=0.22, color="#333333"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                        mutation_scale=16, linewidth=1.6, color=color, zorder=3)
    ax.add_patch(a)
    if label:
        ax.text((x0 + x1) / 2, max(y0, y1) + lab_dy, label, ha="center",
                va="bottom", fontsize=6.8, color="#555555", zorder=4,
                linespacing=1.3)


def main():
    global FIG
    from config.settings import settings
    FIG = settings.paths.figures_dir
    FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.5, 9))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0.2, 9.0)
    ax.axis("off")

    # ============ 第一行：输入 → ①②③ ============
    R = dict(fill="#F2F2F2", edge="#333333")
    _box(ax, 0.4, 6.0, 2.3, 8.0, **R)
    ax.text(1.35, 7.55, "输入", ha="center", fontsize=11, fontweight="bold")
    ax.text(1.35, 6.85, "故障描述\n+ 原始日志", ha="center", va="center",
            fontsize=9)

    _box(ax, 3.0, 6.0, 5.0, 8.0, **R)
    ax.text(4.0, 7.6, "① 证据收集", ha="center", fontsize=11,
            fontweight="bold")
    ax.text(4.0, 6.75, "ReAct Agent\n4 工具轮转\n(log/metric/rag/kb)\nk_min 收集策略",
            ha="center", va="center", fontsize=8.5)

    _box(ax, 5.7, 6.0, 7.7, 8.0, **R)
    ax.text(6.7, 7.6, "② 证据图构建", ha="center", fontsize=11,
            fontweight="bold")
    ax.text(6.7, 6.7, "LLM 关系抽取\nsupports / contradicts\n/ irrelevant\n(规则回退)",
            ha="center", va="center", fontsize=8.5)

    _box(ax, 8.4, 6.0, 10.4, 8.0, **R)
    ax.text(9.4, 7.6, "③ 边级质检", ha="center", fontsize=11,
            fontweight="bold")
    ax.text(9.4, 6.75, "GAT 可疑边检测\n降权\nw' = w × (1 − p)",
            ha="center", va="center", fontsize=8.5)

    # ============ ④ 充分性判决（右侧大框 + 三段式放大框） ============
    _box(ax, 11.0, 4.3, 13.8, 8.4, fill="#E4E4E4", edge="#111111", lw=1.8)
    ax.text(12.4, 8.0, "④ 证据充分性判决", ha="center", fontsize=11,
            fontweight="bold")
    ax.text(12.4, 7.45, "SufficiencyScore\nσ(Σ 加权证据)", ha="center",
            va="center", fontsize=8.5)

    _box(ax, 11.25, 4.55, 13.55, 6.85, fill="white", edge="#555555",
         lw=1.1, dashed=True)
    ax.text(12.4, 6.5, "三段式判决", ha="center", fontsize=9,
            fontweight="bold")
    ax.text(12.4, 5.62, "① score < τ(0.6) → 拒\n"
                        "② score > θ_high(0.858) → 拒\n"
                        "③ 带内 ∧ ACCEPT → 放行",
            ha="center", va="center", fontsize=8.5, linespacing=1.6)

    # ============ VRC 报告（中下，避开第一行框的下沿） ============
    _box(ax, 5.5, 3.5, 8.6, 5.6, fill="#F7F7F7", edge="#333333")
    ax.text(7.05, 5.15, "VRC 诊断报告", ha="center", fontsize=11,
            fontweight="bold")
    ax.text(7.05, 4.2, "· verdict\n· score / confidence\n· 证据清单\n· 可疑边报告",
            ha="center", va="center", fontsize=8.5)

    # ============ 底部支撑层（虚线横条） ============
    _box(ax, 0.4, 0.7, 13.8, 2.9, fill="white", edge="#888888", lw=1.2,
         dashed=True, radius=0.06)
    ax.text(0.7, 2.45, "支撑层", fontsize=10, fontweight="bold",
            color="#666666")

    _box(ax, 0.8, 0.95, 4.7, 2.1, fill="#FAFAFA", edge="#888888", lw=1.0,
         dashed=True)
    ax.text(2.75, 1.52, "Drain3 日志解析\n(模板化预处理)", ha="center",
            va="center", fontsize=8.5)

    _box(ax, 5.0, 0.95, 8.9, 2.1, fill="#FAFAFA", edge="#888888", lw=1.0,
         dashed=True)
    ax.text(6.95, 1.52, "参数标定（离线一次）\nBO ρ=0.882 / τ / θ_high",
            ha="center", va="center", fontsize=8.5)

    _box(ax, 9.2, 0.95, 13.5, 2.1, fill="#FAFAFA", edge="#888888", lw=1.0,
         dashed=True)
    ax.text(11.35, 1.52, "OpenAI 兼容 LLM 接入层\nvLLM · Qwen3-4B · 规则回退",
            ha="center", va="center", fontsize=8.5)

    # ============ 主流程箭头（标注从简，细节留正文） ============
    _arrow(ax, 2.3, 7.0, 3.0, 7.0)
    _arrow(ax, 5.0, 7.0, 5.7, 7.0, "原始证据", lab_dy=0.12)
    _arrow(ax, 7.7, 7.0, 8.4, 7.0, "证据图 G", lab_dy=0.12)
    _arrow(ax, 10.4, 7.0, 11.0, 7.0, "G′", lab_dy=0.30)
    _arrow(ax, 11.0, 4.5, 8.6, 4.5, "verdict+score\n证据清单", lab_dy=0.28)

    ax.text(0.45, 3.15, "（各模块按需调用支撑层）", fontsize=8,
            color="#888888", ha="left")

    out = FIG / "fig_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] {out.name}")


if __name__ == "__main__":
    main()
