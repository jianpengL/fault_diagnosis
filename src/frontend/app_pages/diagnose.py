"""诊断页：真实样本 → ReAct 收集 → 建图 → GNN 降权 → VRC 三段式认证。"""
from __future__ import annotations

import random

import pandas as pd
import streamlit as st

from src.frontend.diag_service import (
    experiment_params,
    load_pool,
    run_diagnosis,
)

st.title("真实样本诊断")
st.caption("BGL/HDFS 样本池 → ReAct 证据收集 → GNN 边质检 → VRC 三段式因果认证")

pool = load_pool()
params = experiment_params()

# ---------- 侧栏选择 ----------
with st.sidebar:
    st.header("样本选择")
    dataset = st.segmented_control("数据集", ["hdfs", "bgl"], key="ds",
                                   default="hdfs")

    level_names = {0: "L0 幻觉/对照", 1: "L1 临界", 2: "L2 弱充分", 3: "L3 充分"}
    lv_pick = st.pills(
        "充分性等级",
        [3, 2, 1, 0],
        format_func=lambda v: level_names[v],
        selection_mode="multi", key="lv", default=[3, 2, 1, 0],
    )

    ds_pool = [s for s in pool if s.dataset == dataset]
    if lv_pick:
        ds_pool = [s for s in ds_pool if s.sufficiency_level in lv_pick]
    if not ds_pool:
        st.warning("该组合下无样本")
        st.stop()

    random.seed()
    if st.button("随机换一条", icon=":material/shuffle:"):
        st.session_state["sample_idx"] = random.randrange(len(ds_pool))
    sample_idx = st.session_state.get("sample_idx", 0) % len(ds_pool)
    sample = ds_pool[sample_idx]

    st.divider()
    st.header("诊断选项")
    use_gnn = st.toggle("GNN 边质检", value=True, key="gnn",
                        help="GNN 可疑边降权（边级质检）")
    inject = st.toggle(
        "幻觉注入演示", value=sample.sufficiency_level == 0, key="inject",
        help="level 0 样本注入 3 条跨类型借边幻觉（E1 口径），"
             "演示三段式判决的幻觉抑制")

# ---------- 样本信息 ----------
st.subheader("样本信息")
c1, c2, c3, c4 = st.columns(4)
c1.metric("样本 ID", sample.sample_id, border=True)
c2.metric("数据集", sample.dataset, border=True)
c3.metric("充分性等级", f"L{sample.sufficiency_level}", border=True)
c4.metric("故障类型", sample.fault_type, border=True)

with st.container(border=True):
    st.markdown(f"**故障描述**  \n{sample.fault_description}")
    st.markdown(f"**根因假设**  \n{sample.root_cause}")
    st.caption(
        f"预标：根因正确={sample.root_cause_correct}，"
        f"幻觉标记={sample.is_hallucination}，"
        f"证据 {sum(1 for sp in sample.evidence_specs if getattr(sp[3], 'value', sp[3]) == 'supports')}"
        f" supports / 共 {len(sample.evidence_specs)} 条")

run_slot = st.container()
if st.button("运行诊断", type="primary", icon=":material/play_arrow:",
             width="stretch", key="run_diag"):
    with run_slot:
        with st.spinner("诊断中：ReAct 收集 → 建图 → GNN → VRC 认证…"):
            r = run_diagnosis(sample, params, use_gnn=use_gnn,
                              inject_hallucination=inject)

        # ---------- 判决 ----------
        st.subheader("VRC 认证判决")
        ok, err = st.columns([3, 1])
        if r["verdict_pass"]:
            ok.success("判定：结论可信（三段式通过）", icon=":material/check_circle:")
        else:
            ok.error("判定：结论存疑（三段式未通过，fail-safe 拒答）",
                     icon=":material/error:")
        if r["gnn_error"]:
            err.warning(f"GNN 降级：{r['gnn_error'][:40]}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SufficiencyScore", f"{r['score']:.4f}",
                  help="健康带内为可信：tau 下界 0.6 ~ 上界 0.858")
        m2.metric("k_min", str(r["k_min_str"]),
                  help="最小翻转证据集大小（∞ = 无需翻转即成立）")
        m3.metric("认证置信度", f"{r['confidence']:.4f}")
        m4.metric("评分档位", r["label"], border=True)

        st.caption(
            f"三段式：score {r['score']:.3f} "
            f"{'≥' if r['score'] >= r['tau'] else '<'} tau 下界 {r['tau']}（"
            f"{'过' if r['score'] >= r['tau'] else '证据不足'}） · "
            f"{'≤' if r['score'] <= r['theta_high'] else '>'} 上界 {r['theta_high']}（"
            f"{'过' if r['score'] <= r['theta_high'] else '疑似幻觉堆分'}） · "
            f"verdict={r['verdict']} | 收集证据 {r['n_collected']} 条 / "
            f"工具调用 {r['n_tool_calls']} 次 / 建图边数 {r['n_edges']}"
            f"（supports {r['n_supports']}）")

        # ---------- 证据图（力导向） ----------
        st.subheader("证据图")
        st.markdown(
            "节点 = 证据（**形状+颜色**区分来源："
            "<span style='color:#1e88e5'>● 原始日志</span> · "
            "<span style='color:#fb8c00'>◆ 系统指标</span> · "
            "<span style='color:#8e24aa'>▭ RAG案例</span> · "
            "<span style='color:#00897b'>▲ 工具输出</span>"
            "&nbsp;&nbsp;|&nbsp;&nbsp;边 = 与根因的关系："
            "<span style='color:#2e7d32'>━ 支持</span> · "
            "<span style='color:#c62828'>━ 矛盾</span> · "
            "<span style='color:#9e9e9e'>━ 无关</span>"
            "&nbsp;&nbsp;|&nbsp;&nbsp;"
            "<span style='color:#ef6c00'>⚠ 橙色虚线 = GNN 检出的可疑边</span>）",
            unsafe_allow_html=True)
        st.caption("节点大小 / 边宽 = 置信度；鼠标悬停查看详情，"
                   "可拖拽节点、滚轮缩放；悬停某节点时高亮其邻接关系")
        st.echarts_chart(
            r["graph_option"], height=520,
            alt="力导向证据图：中心为根因节点，四周为证据节点，"
                "支持边绿色、矛盾红色、无关灰色、可疑边橙色虚线，"
                "节点形状与颜色区分证据来源类型")

        # ---------- 可疑边 ----------
        if r["suspicious"]:
            st.subheader(f"GNN 检出的可疑边（{len(r['suspicious'])} 条）")
            st.dataframe(pd.DataFrame(r["suspicious"]),
                         alt="GNN 可疑边列表：边 ID、可疑概率、降权前后权重",
                         hide_index=True)

        # ---------- 证据明细 ----------
        st.subheader("证据边明细")
        st.dataframe(pd.DataFrame(r["edges"]),
                     alt="证据边明细表：来源、类型、关系、置信度与降权标记",
                     hide_index=True, height=260)

        # ---------- 补充信息 ----------
        col_a, col_b = st.columns(2)
        with col_a:
            if r["missing_evidence"]:
                st.info(f"缺失证据方向：{r['missing_evidence']}")
            if r["note"]:
                st.caption(f"备注：{r['note']}")
            if r["flip_set"]:
                st.caption(f"关键边集（flip_set）：{r['flip_set']}")
        with col_b:
            st.caption(f"删除轨迹（score 随边删除的变化）：{r['scores_trace']}")

        with st.expander("VRC 认证报告（原始 JSON）"):
            st.json(r["report_dict"], expanded=False)
