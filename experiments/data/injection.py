"""假阳性/假阴性/硬负例误差注入（扩充 GNN 训练数据）。

对应开题报告 §4.1.4、§3.1.3。

三种注入模式：
  FP（假阳性）  irrelevant → supports
  FN（假阴性）  supports → irrelevant
  FA（硬负例）  从其他样本借一条真 supports 证据放入当前图
                （语义相近但不支持当前根因）

v2 关键改进——置信度协同伪装（camouflage）：
  旧版只改 relation，不动 llm_confidence / weight，导致注入边在
  (relation, llm_confidence) 特征平面上线性可分（FP 边 relation=supports
  但置信度仍是 irrelevant 档），GNN 不需要语义特征即可满分，F1 虚高。
  v2 以 ``camouflage_rate`` 的概率把注入边的 llm_confidence 与 weight
  重采样为**同图内对应真实关系的观测分布**（图内校准，自适应参数变化），
  逼 GNN 使用节点语义特征判断"内容是否真支持根因"。
  剩余 (1-camouflage_rate) 保留粗糙痕迹，模拟"粗心 LLM"的真实错误形态。

  FA 边同时伪装 timestamp 到目标图 fault_time 附近，消除时间线索，
  是三者中最难的一类——只能靠细粒度语义区分。
"""
from __future__ import annotations

import random
from copy import deepcopy

from src.evidence_graph.models import EvidenceGraph, EvidenceNode, Relation
from src.gnn.dataset import GraphSample


def _rel(d) -> Relation:
    r = d.get("relation")
    return r if isinstance(r, Relation) else Relation(r)


def _sample_from(values: list[float], rng: random.Random, fallback: float) -> float:
    """从观测分布随机采样（图内校准）；空池用 fallback。"""
    return rng.choice(values) if values else fallback


def inject_errors_global(graphs: list[EvidenceGraph],
                         fp_rate: float = 0.15,
                         fn_rate: float = 0.15,
                         rng: random.Random | None = None,
                         fa_rate: float = 0.0,
                         camouflage_rate: float = 0.85,
                         donor_groups: list[str] | None = None,
                         ) -> list[tuple[EvidenceGraph, list[int]]]:
    """跨图全局按比例注入 FP/FN/FA，返回 [(注入后图, 边标签列表)]。

    单图边数仅 2~5 条时，按图注入 ``int(n*rate)`` 会截断为 0；
    因此在全部图的边池上做全局配额：先按比例算出 FP/FN 总数，
    再从对应 relation 的边中随机抽样改为错误标注。

    FA（硬负例）按图级概率注入：每张图以 ``fa_rate`` 的概率从 donor 池
    借入 1 条边作为错误边。``donor_groups`` 提供时（图序号→组标识，如
    数据集名），只借**同组其他图**的边——模拟"同一系统日志库内的检索
    污染"（与 E1 幻觉注入同构造），语义中等贴近，是对 GNN 最有训练
    价值的硬负例形态；缺省跨组随机借。
    """
    rng = rng or random.Random()

    # ---- donor 池：各图自身的真 supports 证据（借边来源，用注入前的干净数据）
    donors: list[tuple[int, EvidenceNode]] = []
    for gi, G in enumerate(graphs):
        for u in G.graph.nodes:
            d = G.graph.nodes[u]
            if d.get("kind") != "evidence":
                continue
            ev: EvidenceNode = d["data"]
            if ev.relation == Relation.SUPPORTS:
                donors.append((gi, ev))

    fp_pool: list[tuple[int, str]] = []   # (图序号, 边 eid) relation=irrelevant
    fn_pool: list[tuple[int, str]] = []   # relation=supports
    for gi, G in enumerate(graphs):
        for u, _, d in G.graph.edges(data=True):
            rel = _rel(d)
            if rel == Relation.IRRELEVANT:
                fp_pool.append((gi, u))
            elif rel == Relation.SUPPORTS:
                fn_pool.append((gi, u))

    n_fp = round(len(fp_pool) * fp_rate)
    n_fn = round(len(fn_pool) * fn_rate)
    fp_set = set(rng.sample(fp_pool, min(n_fp, len(fp_pool)))) if fp_pool else set()
    fn_set = set(rng.sample(fn_pool, min(n_fn, len(fn_pool)))) if fn_pool else set()

    # ---- 图内校准分布：伪装值从本图真实边观测采样，自适应参数/数据集差异
    def _calib(G: EvidenceGraph) -> dict[str, list[float]]:
        sup_llm, sup_w, irr_llm, irr_w = [], [], [], []
        for u, _, d in G.graph.edges(data=True):
            rel = _rel(d)
            if rel == Relation.SUPPORTS:
                sup_llm.append(float(d.get("llm_confidence", 0.5)))
                sup_w.append(float(d.get("weight", 0.5)))
            elif rel == Relation.IRRELEVANT:
                irr_llm.append(float(d.get("llm_confidence", 0.5)))
                irr_w.append(float(d.get("weight", 0.5)))
        return {"sup_llm": sup_llm, "sup_w": sup_w,
                "irr_llm": irr_llm, "irr_w": irr_w}

    out: list[tuple[EvidenceGraph, list[int]]] = []
    n_fa = 0
    for gi, G in enumerate(graphs):
        G2 = G.copy()
        calib = _calib(G)
        ft = G2.fault_time

        # ---- FA 硬负例：借一条**其他样本**的真 supports 边插入（打标签前）
        if fa_rate > 0 and donors:
            if donor_groups is not None and gi < len(donor_groups):
                foreign = [ev for g, ev in donors
                           if g != gi and donor_groups[g] == donor_groups[gi]]
            else:
                foreign = [ev for g, ev in donors if g != gi]
            if foreign and rng.random() < fa_rate:
                ev_src = rng.choice(foreign)
                new_ev = deepcopy(ev_src)
                new_ev.eid = f"fa_{gi}_{ev_src.eid}"
                new_ev.relation = Relation.SUPPORTS   # 保持 supports 标注
                new_ev.is_error = 1                   # 但在当前根因下是错误边
                new_ev.ground_truth_relation = None
                if ft > 0:
                    # 伪装时间：落到目标图故障窗口 ±10 分钟，消除时间线索
                    new_ev.timestamp = ft + rng.uniform(-600, 600)
                G2.add_evidence(new_ev)
                n_fa += 1

        labels: list[int] = []
        for u, _, d in list(G2.graph.edges(data=True)):
            ev = G2.graph.nodes[u]["data"]
            if ev.is_error == 1 and u.startswith("fa_"):
                labels.append(1)               # FA 硬负例
                continue
            if (gi, u) in fp_set:              # 假阳性：irrelevant → supports
                d["relation"] = Relation.SUPPORTS
                ev.relation = Relation.SUPPORTS
                ev.is_error = 1
                if rng.random() < camouflage_rate:
                    # 协同伪装：置信度提到 supports 正常档（同图校准）
                    new_llm = _sample_from(calib["sup_llm"], rng, 0.70)
                    new_w = _sample_from(calib["sup_w"], rng, 0.50)
                    d["llm_confidence"] = new_llm
                    d["weight"] = new_w
                    ev.llm_confidence = new_llm
                    ev.confidence = new_w
                labels.append(1)
            elif (gi, u) in fn_set:            # 假阴性：supports → irrelevant
                d["relation"] = Relation.IRRELEVANT
                ev.relation = Relation.IRRELEVANT
                ev.is_error = 1
                if rng.random() < camouflage_rate:
                    # 协同伪装：置信度降到 irrelevant 正常档（同图校准）
                    new_llm = _sample_from(calib["irr_llm"], rng, 0.30)
                    new_w = _sample_from(calib["irr_w"], rng, 0.45)
                    d["llm_confidence"] = new_llm
                    d["weight"] = new_w
                    ev.llm_confidence = new_llm
                    ev.confidence = new_w
                labels.append(1)
            else:
                ev.is_error = 0
                labels.append(0)
        out.append((G2, labels))
    return out


def build_injected_samples(clean_graphs: list[EvidenceGraph],
                           fp_rate: float = 0.15,
                           fn_rate: float = 0.15,
                           seed: int = 42,
                           n_variants: int = 1,
                           fa_rate: float = 0.0,
                           camouflage_rate: float = 0.85,
                           donor_groups: list[str] | None = None,
                           ) -> list[GraphSample]:
    """对干净图批量注入误差，返回 GraphSample 列表（含 is_error 边标签）。

    ``n_variants > 1`` 时对同一张图生成多个不同注入副本（数据增广），
    用于把训练边规模从 ~6000 扩充到 T3 要求的 ~17600。
    注入在全部图的边池上做全局配额（见 ``inject_errors_global``），
    保证整体 FP/FN 比例精确等于设定值。
    """
    rng = random.Random(seed)
    samples: list[GraphSample] = []
    for k in range(n_variants):
        # 每个变体独立注入：copy 在 inject_errors_global 内部完成，不污染干净图
        injected = inject_errors_global(clean_graphs, fp_rate, fn_rate, rng,
                                        fa_rate=fa_rate,
                                        camouflage_rate=camouflage_rate,
                                        donor_groups=donor_groups)
        for injected_graph, labels in injected:
            edge_ids = [u for u, _, _ in injected_graph.graph.edges(data=True)]
            samples.append(GraphSample(
                graph=injected_graph, edge_labels=labels, edge_ids=edge_ids,
                source=f"l2_injected_v{k}",
            ))
    return samples
