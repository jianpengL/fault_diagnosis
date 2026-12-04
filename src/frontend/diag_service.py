"""真实诊断服务层：样本池加载、GNN 资源、单样本端到端诊断。

复用 E8 已验证的样本驱动链路（标注 relation 口径 + 跨类型借边幻觉注入），
供 Streamlit 前端调用。缓存策略：
- 样本池 @st.cache_data（FaultSample 可 pickle）
- GNN 模型 @st.cache_resource（共享权重对象）
- 幻觉内容池模块级构建一次
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from experiments.data.dataset import load_processed_samples
from experiments.e1_hallucination import _experiment_params
from experiments.e8_comprehensive_rl import (
    THETA_SCORE_HIGH,
    _build_graph,
    _cross_type_donors_fn,
    _make_sample_tools,
)
from src.agent.react_agent import ReActAgent
from src.gnn.inference import gnn_enhance_graph
from src.gnn.train import load_trained_gnn
from src.vrc.certifier import certify

REL_COLOR = {"supports": "#2e7d32", "contradicts": "#c62828",
             "irrelevant": "#9e9e9e"}
REL_NAME = {"supports": "支持", "contradicts": "矛盾", "irrelevant": "无关"}

# 证据来源 → 节点视觉编码（颜色 + 形状双层编码，与边的 relation 配色正交）
SRC_STYLE = {
    "原始日志": {"color": "#1e88e5", "symbol": "circle"},
    "系统指标": {"color": "#fb8c00", "symbol": "diamond"},
    "RAG案例": {"color": "#8e24aa", "symbol": "roundRect"},
    "工具输出": {"color": "#00897b", "symbol": "triangle"},
}


@st.cache_data(ttl="1h", show_spinner="加载样本池…")
def load_pool() -> list:
    """全部样本（hdfs + bgl）。FaultSample 可 pickle，可被 cache_data 序列化。"""
    return load_processed_samples("hdfs") + load_processed_samples("bgl")


@st.cache_resource(show_spinner="加载 GNN 模型…")
def load_gnn():
    """共享 GNN 推理资源（权重只加载一次）。"""
    return load_trained_gnn()


@st.cache_resource(show_spinner=False)
def load_donors():
    """跨类型借边幻觉内容池（E1 同口径，模块级一次构建）。"""
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    return _cross_type_donors_fn(pool)


def experiment_params() -> dict:
    """T5+T6 标定参数。"""
    return _experiment_params()


def run_diagnosis(sample, params: dict, use_gnn: bool = True,
                  inject_hallucination: bool = True) -> dict:
    """单样本端到端诊断：ReAct 收集 → 建图（标注 relation）→ GNN 降权 →
    VRC 三段式认证。返回前端渲染所需的全部结构。"""
    donors = load_donors()
    agent = ReActAgent(tools=_make_sample_tools(
        sample, donors(sample) if inject_hallucination else None), max_steps=8)
    state = agent.run(sample.fault_description)
    G = _build_graph(sample, state["evidence"], params)

    suspicious = []
    gnn_used = False
    gnn_error = None
    if use_gnn:
        try:
            gnn = load_gnn()
            G, suspicious = gnn_enhance_graph(G, gnn)
            gnn_used = True
        except Exception as e:
            gnn_error = str(e)

    rep = certify(G, params)
    verdict_pass = (rep.verdict.value == "ACCEPT" and rep.score <= THETA_SCORE_HIGH)

    # 证据边表
    downgraded = {s.edge_id for s in suspicious}
    edges = []
    for ev in G.evidence_nodes():
        edges.append({
            "边 ID": ev.eid,
            "来源": ev.source.value if hasattr(ev.source, "value") else str(ev.source),
            "类型": ev.e_type.value if hasattr(ev.e_type, "value") else str(ev.e_type),
            "关系": ev.relation.value if hasattr(ev.relation, "value") else str(ev.relation),
            "置信度": round(float(ev.confidence), 3),
            "GNN 降权": "是" if ev.eid in downgraded else "—",
            "内容": ev.content[:80],
        })

    # ECharts 力导向证据图（节点 <12，series.data 内联）
    sus_map = {s.edge_id: s for s in suspicious}
    nodes = [{
        "id": "R", "name": "根因 R", "symbolSize": 56,
        "symbol": "circle",
        "itemStyle": {"color": "#1565c0",
                      "borderColor": "#0d3c66", "borderWidth": 3,
                      "shadowBlur": 12, "shadowColor": "rgba(21,101,192,0.45)"},
        "label": {"show": True, "position": "inside", "color": "#ffffff",
                  "fontSize": 13, "fontWeight": "bold"},
    }]
    links = []
    for ev in G.evidence_nodes():
        rel = ev.relation.value if hasattr(ev.relation, "value") else str(ev.relation)
        color = REL_COLOR.get(rel, "#9e9e9e")
        src = ev.source.value if hasattr(ev.source, "value") else str(ev.source)
        style = SRC_STYLE.get(src, {"color": "#607d8b", "symbol": "circle"})
        s_obj = sus_map.get(ev.eid)
        sus = s_obj is not None
        short = ev.eid.rsplit("_b", 1)[-1] if "_b" in ev.eid else ev.eid[-6:]
        node = {
            "id": ev.eid,
            "name": f"{REL_NAME.get(rel, rel)}·{src}",
            "symbol": style["symbol"],
            "symbolSize": 16 + 24 * float(ev.confidence),
            "itemStyle": {"color": style["color"],
                          "borderColor": "#ef6c00" if sus else "rgba(0,0,0,0.18)",
                          "borderWidth": 3 if sus else 1.2,
                          "shadowBlur": 6 if sus else 0,
                          "shadowColor": "rgba(239,108,0,0.55)"},
            "label": {"show": True, "position": "right", "fontSize": 11,
                      "color": "#37474f",
                      "formatter": short if not sus else f"⚠ {short}"},
        }
        if sus:
            node["name"] += f" · 可疑p={s_obj.suspicious_prob:.2f} " \
                            f"w {s_obj.original_weight:.2f}→{s_obj.new_weight:.2f}"
        nodes.append(node)
        links.append({
            "source": "R", "target": ev.eid, "value": rel,
            "name": f"{REL_NAME.get(rel, rel)} · conf {ev.confidence:.2f}"
                    + (" · GNN 降权" if sus else ""),
            "lineStyle": {"color": color, "width": 1.5 + 3.5 * float(ev.confidence),
                          "opacity": 0.85,
                          "type": "dashed" if sus else "solid"},
        })

    return {
        "verdict": rep.verdict.value,
        "verdict_pass": verdict_pass,
        "score": round(float(rep.score), 4),
        "k_min": rep.k_min,
        "k_min_str": rep.k_min if rep.k_min != float("inf") else "∞",
        "confidence": round(float(rep.confidence), 4),
        "label": rep.label,
        "theta_high": THETA_SCORE_HIGH,
        "tau": params.get("tau", 0.6),
        "flip_set": rep.flip_set,
        "missing_evidence": rep.missing_evidence,
        "note": rep.note,
        "scores_trace": [round(s, 3) for s in rep.scores_trace],
        "report_dict": rep.to_dict(),
        "edges": edges,
        "n_edges": G.number_of_edges(),
        "n_supports": len(G.supports()),
        "n_collected": len(state["evidence"]),
        "n_tool_calls": state["tool_call_count"],
        "root_cause": rep.root_cause,
        "suspicious": [
            {"edge_id": s.edge_id,
             "suspicious_prob": round(s.suspicious_prob, 4),
             "original_weight": round(s.original_weight, 4),
             "new_weight": round(s.new_weight, 4)}
            for s in suspicious
        ],
        "gnn_used": gnn_used,
        "gnn_error": gnn_error,
        "graph_option": {
            "tooltip": {"trigger": "item", "formatter": "{b}",
                        "backgroundColor": "rgba(255,255,255,0.96)",
                        "borderColor": "#90a4ae",
                        "textStyle": {"color": "#263238", "fontSize": 12}},
            "series": [{
                "type": "graph", "layout": "force", "roam": True,
                "repulsion": 340, "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": 9,
                "force": {"edgeLength": [70, 150], "gravity": 0.12,
                          "repulsion": 340, "layoutAnimation": True},
                "emphasis": {"focus": "adjacency",
                             "lineStyle": {"width": 5}},
                "data": nodes, "links": links,
            }],
        },
    }
