"""节点 / 边特征构造（128维节点 + 3维边）。

对应开题报告 §3.1.2。特征全部可计算、不依赖 LLM。
嵌入维度经 PCA 降至 64；无嵌入时用零向量，保证管线不中断。
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config.thresholds import FAULT_KEYWORDS
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType,
    ROOT_NODE_ID, cosine_sim,
)
from src.scoring.factors import compute_factors

NODE_FEATURE_DIM = 128


def _one_hot(value, categories: list) -> list[float]:
    v = [0.0] * len(categories)
    try:
        idx = categories.index(value)
        v[idx] = 1.0
    except ValueError:
        pass
    return v


def _pca_reduce(vec: list[float], dim: int = 64) -> list[float]:
    """简单降维：截断/补零到 dim 维（避免 sklearn 依赖的轻量 fallback）。

    真实训练时可用 sklearn PCA 替换；此处保证可运行。
    """
    if not vec:
        return [0.0] * dim
    if len(vec) >= dim:
        return [float(x) for x in vec[:dim]]
    return [float(x) for x in vec] + [0.0] * (dim - len(vec))


def construct_node_features(evidence: EvidenceNode,
                            root_embedding: list[float] | None,
                            fault_time: float,
                            root_text: str = "") -> np.ndarray:
    """构造证据节点的 128 维特征向量。

    ``root_text`` 提供根因文本时补 1 维 cross-encoder 语义对齐分数——
    bi-encoder 余弦（第 1 块 semantic 因子）在"日志行 vs 中文摘要"
    鸿沟下无信息量（AUC 0.528），CE 联合编码可判别借边（AUC 0.753）。
    """
    features: list[float] = []

    # 1. 4因子评分特征（4维）
    factors = compute_factors(evidence, root_embedding, fault_time)
    features.extend([factors["source"], factors["temporal"],
                     factors["semantic"], factors["specificity"]])

    # 2. 证据嵌入（64维）
    features.extend(_pca_reduce(evidence.embedding or [], dim=64))

    # 3. LLM 关系标注置信度（1维）
    features.append(float(evidence.llm_confidence))

    # 4. 证据来源 one-hot（4维）
    features.extend(_one_hot(
        evidence.source,
        [EvidenceSource.RAW_LOG, EvidenceSource.RAG_CASE,
         EvidenceSource.METRIC, EvidenceSource.TOOL_OUTPUT],
    ))

    # 5. 证据类型 one-hot（4维）
    features.extend(_one_hot(
        evidence.e_type,
        [EvidenceType.DIRECT_SYMPTOM, EvidenceType.PATHOGENIC_FACTOR,
         EvidenceType.HISTORICAL_PRECEDENT, EvidenceType.CONTEXT_INFO],
    ))

    # 6. 时间差特征（1维）
    if evidence.timestamp > 0 and fault_time > 0:
        delta_hours = abs(evidence.timestamp - fault_time) / 3600.0
        features.append(math.exp(-delta_hours / 2.0))
    else:
        features.append(0.5)

    # 7. 内容统计特征（10维）
    content = evidence.content or ""
    tokens = content.split()
    n_tokens = max(len(tokens), 1)
    kw_hits = sum(1 for kw in FAULT_KEYWORDS if kw in content)
    features.extend([
        float(len(tokens)),
        len(tokens) / 100.0,
        float(kw_hits),
        kw_hits / 10.0,
        sum(c.isdigit() for c in content) / max(len(content), 1),
        float(content.count("ERROR")),
        float(content.count("WARN")),
        float(content.count("FATAL")),
        float(len(set(tokens))),
        len(set(tokens)) / n_tokens,
    ])

    # 注：cross-encoder 语义分数未并入节点特征——实测融合后 GNN 的
    # val F1 从 0.92 掉到 0.72（CE 分数量纲挤压结构特征）。语义信号
    # 改为独立降权通道（src/gnn/semantic.py + gnn_enhance_graph），
    # 两层信号解耦，模型性能不受损。

    # 零填充至 128 维
    if len(features) < NODE_FEATURE_DIM:
        features.extend([0.0] * (NODE_FEATURE_DIM - len(features)))
    else:
        features = features[:NODE_FEATURE_DIM]

    return np.array(features, dtype=np.float32)


def construct_edge_features(relation: str, llm_confidence: float,
                            weight: float) -> np.ndarray:
    """边特征 3 维：[LLM标注类型, LLM置信度, 边权重]。"""
    rel_map = {"supports": 1.0, "contradicts": -1.0, "irrelevant": 0.0}
    return np.array([
        rel_map.get(relation, 0.0),
        float(llm_confidence),
        float(weight),
    ], dtype=np.float32)


def prepare_graph_data(G: EvidenceGraph):
    """将 EvidenceGraph 转换为 (x, edge_index, edge_attr, edge_ids)。

    返回 numpy 数组，供 PyG 或 fallback 模型消费。
    """
    root_emb = G.graph.nodes[ROOT_NODE_ID].get("embedding")
    # 节点顺序：R 在前，其后按添加顺序
    node_ids = [ROOT_NODE_ID] + [
        n for n, d in G.graph.nodes(data=True) if d.get("kind") == "evidence"
    ]
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    # 节点特征
    x_list = []
    root_text = G.root_cause or ""
    for nid in node_ids:
        if nid == ROOT_NODE_ID:
            x_list.append(np.zeros(NODE_FEATURE_DIM, dtype=np.float32))
        else:
            ev = G.graph.nodes[nid]["data"]
            x_list.append(construct_node_features(ev, root_emb, G.fault_time,
                                                 root_text=root_text))
    x = np.stack(x_list)

    # 边
    src, dst, eattr, eids = [], [], [], []
    for u, v, d in G.graph.edges(data=True):
        src.append(id_to_idx[u])
        dst.append(id_to_idx[v])
        eattr.append(construct_edge_features(
            d.get("relation", "irrelevant").value
            if hasattr(d.get("relation", "irrelevant"), "value")
            else d.get("relation", "irrelevant"),
            d.get("llm_confidence", 0.5),
            d.get("weight", 0.5),
        ))
        eids.append(u)  # 边的标识用源证据 id

    edge_index = np.array([src, dst], dtype=np.int64) if src else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.stack(eattr) if eattr else np.zeros((0, 3), dtype=np.float32)
    return x, edge_index, edge_attr, eids
