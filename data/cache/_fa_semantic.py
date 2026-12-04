"""方案 B 可行性验证：FA 借边与真 supports 边在语义上是否可分。

核心问题：GNN 现在看不到"证据与根因是否对口"，因为 128 维节点特征里
的语义部分是 PCA 降维后的裸嵌入，没有 cross 特征。若
cos(evidence, root_cause) 在 FA 边与真 supports 边之间存在可分离差异，
则把它作为新特征加入节点特征即可让 GNN 学到语义不对口（预期 FA 检出率
从 5% 升到 50%+）；若两组分布几乎重叠，说明 MiniLM 语义分辨率到顶，
方案 B 不可行，只能走方案 A（诚实定位）。

输出：各组 cos 分布统计 + AUC（FA 作正类、真 supports 作负类）。
"""
import sys

sys.path.insert(0, ".")

import numpy as np
import torch

from config.settings import settings
from src.evidence_graph.embedding import embed_one


def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0

samples = torch.load(settings.paths.gnn_training_dir / "test.pt",
                     weights_only=False)["samples"]

groups: dict[str, list[float]] = {"fa": [], "true_supports": [], "true_irrelevant": []}

for s in samples:
    if not s.source.startswith("l2_injected"):
        continue
    G = s.graph
    root = G.root_cause or ""
    if not root:
        continue
    root_emb = embed_one(root)
    node_by_eid = {u: d for u, d in G.graph.nodes(data=True) if d.get("kind") == "evidence"}
    for eid, y in zip(s.edge_ids, s.edge_labels):
        d = node_by_eid.get(eid)
        if d is None:
            continue
        ev = d["data"]
        rel = getattr(ev.relation, "value", ev.relation)
        ev_emb = embed_one(ev.content)
        cos = float(_cosine(ev_emb, root_emb))
        if eid.startswith("fa_"):
            groups["fa"].append(cos)
        elif y == 1:
            continue                      # FP/FN 注入边不在本验证范围
        elif rel == "supports":
            groups["true_supports"].append(cos)
        elif rel == "irrelevant":
            groups["true_irrelevant"].append(cos)

print(f"{'组':<18}{'n':>6}{'mean':>8}{'p10':>8}{'p50':>8}{'p90':>8}")
for g, v in groups.items():
    a = np.array(v)
    if len(a) == 0:
        continue
    print(f"{g:<18}{len(a):>6}{a.mean():>8.3f}"
          f"{np.percentile(a, 10):>8.3f}{np.percentile(a, 50):>8.3f}"
          f"{np.percentile(a, 90):>8.3f}")

# AUC：FA（正）vs 真 supports（负），score = 1 - cos（越不对口越可疑）
fa = np.array(groups["fa"])
ts = np.array(groups["true_supports"])
if len(fa) and len(ts):
    scores = np.concatenate([-fa, -ts])
    labels = np.concatenate([np.ones(len(fa)), np.zeros(len(ts))])
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    auc = (ranks[labels == 1].sum() - len(fa) * (len(fa) + 1) / 2) / (len(fa) * len(ts))
    print(f"\nAUC(FA vs 真 supports) = {auc:.3f}   "
          f"[>0.70 可行 / 0.60-0.70 勉强 / <0.60 无望]")

    # 若直接以 cos 阈值判定"不对口"，看能捞回多少 FA、误伤多少真边
    for thr in (0.30, 0.35, 0.40, 0.45):
        recall = float((fa < thr).mean())
        fpr = float((ts < thr).mean())
        print(f"  cos<{thr:.2f}: FA 检出 {recall:.1%} / 真 supports 误伤 {fpr:.1%}")
