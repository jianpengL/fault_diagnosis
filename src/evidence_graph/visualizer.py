"""证据图可视化（Plotly + NetworkX）。"""
from __future__ import annotations

from typing import Optional

import networkx as nx

try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

from src.evidence_graph.models import EvidenceGraph, Relation


def plot_evidence_graph(G: EvidenceGraph):
    """用 Plotly 绘制证据图。无 Plotly 时退化为文本描述。"""
    if not _HAS_PLOTLY:
        return _text_describe(G)

    pos = nx.spring_layout(G.graph, seed=42)
    edge_traces = []
    for relation, color in [(Relation.SUPPORTS, "green"),
                            (Relation.CONTRADICTS, "red"),
                            (Relation.IRRELEVANT, "gray")]:
        xs, ys = [], []
        for u, v, d in G.graph.edges(data=True):
            if d.get("relation") == relation:
                xs += [pos[u][0], pos[v][0], None]
                ys += [pos[u][1], pos[v][1], None]
        edge_traces.append(go.Scatter(x=xs, y=ys, mode="lines",
                                       line=dict(color=color, width=2),
                                       name=relation.value))
    node_x, node_y, text = [], [], []
    for n, d in G.graph.nodes(data=True):
        node_x.append(pos[n][0]); node_y.append(pos[n][1])
        text.append(n if n == "R" else d["data"].content[:30])
    node_trace = go.Scatter(x=node_x, y=node_y, mode="markers+text",
                            text=text, marker=dict(size=20, color="lightblue"))
    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(title="证据图", showlegend=True)
    return fig


def _text_describe(G: EvidenceGraph) -> str:
    lines = [f"证据图：根因 R = {G.root_cause}"]
    for ev in G.evidence_nodes():
        lines.append(f"  [{ev.relation.value}] {ev.eid}: {ev.content[:40]} (conf={ev.confidence:.3f})")
    return "\n".join(lines)
