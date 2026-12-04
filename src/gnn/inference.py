"""GNN 推理：边可疑度预测 + 降权，输出质量提升后的图 G'。

对应开题报告 §3.1.5。GNN 输出（边可疑度）直接调整 VRC 输入图的边权重，
是 I1 与 I2 的有机连接点。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    import torch
except ModuleNotFoundError as _exc:  # pragma: no cover - 环境缺失提示
    raise ModuleNotFoundError(
        "GNN 推理需要 PyTorch：请先执行 `pip install torch`，"
        "或使用已配置 torch 的 conda 环境（如 fault_diagnosis）运行。"
    ) from _exc

from config.thresholds import GNN_CONFIG
from src.evidence_graph.models import EvidenceGraph
from src.gnn.features import prepare_graph_data
from src.gnn.model import build_gnn


@dataclass
class SuspiciousEdge:
    edge_id: str
    original_weight: float
    new_weight: float
    suspicious_prob: float


def gnn_enhance_graph(G: EvidenceGraph,
                      gnn_model: Optional[torch.nn.Module] = None,
                      theta_gnn: float = GNN_CONFIG["theta_gnn"],
                      ) -> tuple[EvidenceGraph, list[SuspiciousEdge]]:
    """GNN 检测可疑边并降权，输出质量提升后的图 G' 与可疑边报告。

    参数：
        G: 原始证据图（含 LLM 标注误差）
        gnn_model: 训练好的 GAT 模型；None 时加载已保存权重或随机初始化
        theta_gnn: 可疑阈值，超过此值的边被降权

    返回：
        G': 质量提升后的证据图（可疑边已降权）
        suspicious_report: 可疑边列表（供人工核查）
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if gnn_model is None:
        gnn_model = build_gnn().to(device)
        gnn_model.eval()
    else:
        gnn_model = gnn_model.to(device)
        gnn_model.eval()

    x, edge_index, edge_attr, edge_ids = prepare_graph_data(G)
    if edge_index.shape[1] == 0:
        return G.copy(), []

    x_t = torch.from_numpy(x).to(device)
    ei_t = torch.from_numpy(edge_index).to(device)
    ea_t = torch.from_numpy(edge_attr).to(device)

    with torch.no_grad():
        probs = gnn_model(x_t, ei_t, ea_t).cpu().numpy()

    G_prime = G.copy()
    suspicious_report: list[SuspiciousEdge] = []

    for i, eid in enumerate(edge_ids):
        p_suspicious = float(probs[i])
        if p_suspicious > theta_gnn:
            # 降权策略：权重 × (1 − p_suspicious)
            edge_data = G_prime.graph.get_edge_data(eid, "R")
            if edge_data is None:
                continue
            original_weight = float(edge_data.get("weight", 0.5))
            new_weight = original_weight * (1.0 - p_suspicious)
            G_prime.update_edge_weight(eid, new_weight)
            suspicious_report.append(SuspiciousEdge(
                edge_id=eid,
                original_weight=original_weight,
                new_weight=new_weight,
                suspicious_prob=p_suspicious,
            ))

    return G_prime, suspicious_report
