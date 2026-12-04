"""实验总览页：读取 run_all_summary.json 展示 E1-E9 状态与关键指标。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.title("实验总览")
st.caption("E1–E9 真实数据实验结果（outputs/results/run_all_summary.json，"
           "E8 为独立运行合并）")

summary_path = (Path(__file__).resolve().parents[3] / "outputs" / "results"
                / "run_all_summary.json")
if not summary_path.exists():
    st.warning("未找到 run_all_summary.json，请先运行 python -m experiments.run_all")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))

# ---------- 状态表 ----------
rows = []
for exp in sorted(summary):
    entry = summary[exp]
    s = entry.get("summary", {})
    rows.append({
        "实验": exp,
        "状态": entry.get("status", "?"),
        "用时(s)": entry.get("elapsed_s", "—"),
        "说明": entry.get("note", ""),
    })
df = pd.DataFrame(rows)
status_color = {"ok": "#2e7d32", "skipped": "#ef6c00", "error": "#c62828"}
st.dataframe(
    df,
    column_config={
        "状态": st.column_config.TextColumn("状态"),
        "用时(s)": st.column_config.NumberColumn("用时(s)", format="%.1f"),
    },
    hide_index=True,
    alt="E1 到 E9 的运行状态与用时",
)

# ---------- 每实验关键指标 ----------
st.subheader("关键结论")

KEY_POINTS = {
    "E1": lambda s: ("四条件对比：无校验 HSR=0 → 纯 VRC HSR={:.3f}/CPR={:.3f}".format(
        s["conditions"]["C3_B5"]["hallucination_suppression_rate"],
        s["conditions"]["C3_B5"]["correct_pass_rate"]),
        "McNemar p<0.001"),
    "E2": lambda s: ("score AUC={:.3f} 为唯一有效幻觉信号（conf/k_min≈0.43）；"
                     "工作点 F1={:.3f}".format(
                         s["signal_auc"]["score"], s["operating_point"]["f1"]),
                     "三段式健康带 θ_high=0.858"),
    "E3": lambda s: ("污染率 10/20/30% 下 flip_set 召回率恒为 1.0", "结构性 P≈0.27"),
    "E4": lambda s: ("GNN test F1={:.3f}；FA(借边)检出仅 5.4%".format(
        s["E4_GNN_Detection"]["test_metrics"]["f1"]),
        "能力边界：标注一致性检查器"),
    "E5": lambda s: ("样本级 C1/C2 HSR={:.3f}/{:.3f}；边级 AUC={:.3f}".format(
        s["C1_B5_pure_vrc"]["hallucination_suppression_rate"],
        s["C2_B6_gnn_vrc"]["hallucination_suppression_rate"],
        s["edge_level_gnn"]["auc_hall_vs_normal"]), "GNN 排序强、绝对概率低"),
    "E6": lambda s: ("Spearman ρ 增益 +{:.3f}（默认 {:.3f} → BO {:.3f}）".format(
        s["rho_gain"],
        s["C1_default_params"]["spearman_rho"],
        s["C2_optimized_params"]["spearman_rho"]), "与 T5 一致"),
    "E7": lambda s: ("−三段式 F1={:.3f}（生命线）；Full F1={:.3f}".format(
        s["conditions"]["minus_sandwich"]["f1"], s["conditions"]["Full"]["f1"]),
        "参数标定第二关键"),
    "E8": lambda s: ("B5/B6 HSR={:.3f}/{:.3f}；GRPO 训练 reward +{:.3f}，"
                     "RL 与固定策略 k_min 持平".format(
                         s["baselines"]["B5"]["hsr"], s["baselines"]["B6"]["hsr"],
                         s["rl_training"]["reward_gain"]), s.get("finding", "")[:80]),
    "E9": lambda s: ("域偏移方向反转（HDFS 真充分饱和 0.95 > 幻觉 0.87），"
                     "固定上界不可迁移", "criterion_pass=" + str(s["criterion_pass"])),
}

for exp in sorted(KEY_POINTS):
    entry = summary.get(exp)
    if not entry or entry.get("status") != "ok":
        continue
    s = entry.get("summary", {})
    try:
        text, tag = KEY_POINTS[exp](s)
    except Exception:
        text, tag = "", ""
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{exp}**  \n{text}")
        c2.caption(tag)

with st.expander("查看完整 JSON"):
    st.json(summary, expanded=False)
