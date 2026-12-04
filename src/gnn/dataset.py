"""GNN 训练数据加载与构造（精标注 + 注入误差扩充）。

对应开题报告 §3.1.3、§4.1.4。提供：
- 从精标注样本构造真实边（is_error=0）
- 误差注入：假阳性（irrelevant→supports）、假阴性（supports→irrelevant）
- 目标约 4800 条训练边
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from config.thresholds import INJECTION_CONFIG, GNN_CONFIG
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType, Relation,
    ROOT_NODE_ID,
)
from src.gnn.features import prepare_graph_data


@dataclass
class GraphSample:
    graph: EvidenceGraph
    edge_labels: list[int]   # 每条边 is_error 标签（1=错误标注）
    edge_ids: list[str]
    sample_id: str = ""      # 源样本 id（划分 train/val/test 时不跨集合）
    source: str = ""         # 数据层来源：l1_truth / l2_injected_v{k}


def inject_edge_errors(graph: EvidenceGraph,
                       fp_rate: float = INJECTION_CONFIG["fp_rate"],
                       fn_rate: float = INJECTION_CONFIG["fn_rate"],
                       rng: random.Random | None = None) -> tuple[EvidenceGraph, list[int]]:
    """向干净证据图中注入假阳性/假阴性边，返回新图与边标签。

    假阳性：随机选 irrelevant 边，relation 改 supports（is_error=1）
    假阴性：随机选 supports 边，relation 改 irrelevant（is_error=1）
    """
    rng = rng or random.Random()
    G = graph.copy()
    # 重建为可变图：因为 EvidenceGraph.copy 已是深拷贝
    labels: list[int] = []

    # 收集边
    edges = list(G.graph.edges(data=True))
    irrelevant_eids = [u for u, v, d in edges
                       if _rel(d) == Relation.IRRELEVANT]
    support_eids = [u for u, v, d in edges
                    if _rel(d) == Relation.SUPPORTS]

    # 假阳性注入
    n_fp = int(len(irrelevant_eids) * fp_rate)
    fp_set = set(rng.sample(irrelevant_eids, min(n_fp, len(irrelevant_eids))))

    # 假阴性注入
    n_fn = int(len(support_eids) * fn_rate)
    fn_set = set(rng.sample(support_eids, min(n_fn, len(support_eids))))

    # 应用注入：修改边 relation，同时更新节点 data 的 relation 以保持一致
    for u, v, d in list(G.graph.edges(data=True)):
        eid = u
        ev: EvidenceNode = G.graph.nodes[eid]["data"]
        is_err = 0
        if eid in fp_set:
            d["relation"] = Relation.SUPPORTS
            ev.relation = Relation.SUPPORTS
            ev.is_error = 1
            is_err = 1
        elif eid in fn_set:
            d["relation"] = Relation.IRRELEVANT
            ev.relation = Relation.IRRELEVANT
            ev.is_error = 1
            is_err = 1
        else:
            ev.is_error = 0
        labels.append(is_err)

    return G, labels


def _rel(d) -> Relation:
    r = d.get("relation")
    return r if isinstance(r, Relation) else Relation(r)


class GNNDataset(Dataset):
    """图数据集：每个样本是一张证据图 + 边标签。

    返回 PyG 兼容的 (x, edge_index, edge_attr, labels) 张量。
    """
    def __init__(self, samples: list[GraphSample], precompute: bool = True,
                 drop_cols: Optional[list[int]] = None):
        self.samples = samples
        self._use_cache = precompute
        # 消融支持：置零指定特征列（E4 特征消融用）。
        # copy 后置零，不污染 _feat_cache（缓存仍是完整特征）。
        self.drop_cols = list(drop_cols) if drop_cols else None
        if precompute:
            # 特征缓存挂在 GraphSample 对象上（跨折/跨数据集复用，
            # prepare_graph_data 与折划分无关，同一图只算一次）
            for s in samples:
                if getattr(s, "_feat_cache", None) is None:
                    s._feat_cache = prepare_graph_data(s.graph)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        fc = getattr(s, "_feat_cache", None) if self._use_cache else None
        if fc is not None:
            x, edge_index, edge_attr, edge_ids = fc
        else:
            x, edge_index, edge_attr, edge_ids = prepare_graph_data(s.graph)
        if self.drop_cols:
            x = x.copy()
            x[:, self.drop_cols] = 0.0
        labels = s.edge_labels[:len(edge_ids)] if s.edge_labels else [0] * len(edge_ids)
        return {
            "x": torch.from_numpy(x),
            "edge_index": torch.from_numpy(edge_index),
            "edge_attr": torch.from_numpy(edge_attr),
            "edge_labels": torch.tensor(labels, dtype=torch.float32),
            "edge_ids": edge_ids,
        }


def collate_graphs(batch: list[dict]) -> dict:
    """简单批处理：图小，逐图训练也可；此处做 list 聚合。"""
    return {
        "x": [b["x"] for b in batch],
        "edge_index": [b["edge_index"] for b in batch],
        "edge_attr": [b["edge_attr"] for b in batch],
        "edge_labels": [b["edge_labels"] for b in batch],
        "edge_ids": [b["edge_ids"] for b in batch],
    }


def count_edges(samples: list[GraphSample]) -> int:
    return sum(len(s.edge_labels) for s in samples)
