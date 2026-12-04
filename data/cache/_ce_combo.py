"""双层信号组合验证：GNN（结构）+ cross-encoder（语义）。

目的：CE 分数并入 GNN 特征会让 val F1 从 0.92 掉到 0.72（量纲挤压），
改为独立通道后需确认两件事——
  ① 组合后整体 F1 仍 ≥ GNN 单用（0.945）
  ② FA 硬负例检出率从 5.4% 提升到可用水平

判定式：suspicious = (p_gnn > θ1) OR (ce < θ2)
即在原有结构信号之外，"证据与根因语义明显不对口"也算可疑。
"""
import sys

sys.path.insert(0, ".")

import numpy as np
import torch

from config.settings import settings
from src.gnn.dataset import GNNDataset
from src.gnn.features import prepare_graph_data
from src.gnn.model import build_gnn
from src.gnn.semantic import score_pair

samples = torch.load(settings.paths.gnn_training_dir / "test.pt",
                     weights_only=False)["samples"]

model = build_gnn()
state = torch.load(settings.paths.models_dir / "gnn_best_f1_0945.pt",
                   map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

# 逐样本推理，收集每条边的 (p_gnn, ce, label, group)
rows = []
ds = GNNDataset(samples, precompute=False)
with torch.no_grad():
    for i in range(len(ds)):
        b = ds[i]
        ei = b["edge_index"]
        if ei.shape[1] == 0:
            continue
        probs = model(b["x"], ei, b["edge_attr"]).numpy()
        s = samples[i]
        root = s.graph.root_cause or ""
        node_by_eid = {u: d for u, d in s.graph.graph.nodes(data=True)
                       if d.get("kind") == "evidence"}
        for eid, y, p in zip(s.edge_ids, b["edge_labels"].numpy(), probs):
            d = node_by_eid.get(eid)
            if d is None:
                continue
            ev = d["data"]
            rel = getattr(ev.relation, "value", ev.relation)
            ce = score_pair(ev.content or "", root) if root else 0.5
            if s.source == "l1_truth":
                g = "l1"
            elif eid.startswith("fa_"):
                g = "fa"
            elif y == 1:
                g = "fp" if rel == "supports" else "fn"
            else:
                g = "normal"
            rows.append((float(p), float(ce), int(y), g))

arr = np.array([(r[0], r[1]) for r in rows])
y = np.array([r[2] for r in rows])
grp = np.array([r[3] for r in rows])
p_gnn, ce = arr[:, 0], arr[:, 1]


def metrics(pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)


print(f"{'配置':<28}{'P':>7}{'R':>7}{'F1':>7}{'FA检出':>8}{'正误报':>8}")
base = (p_gnn > 0.5).astype(int)
prec, rec, f1 = metrics(base)
print(f"{'GNN only (θ=0.50)':<28}{prec:>7.3f}{rec:>7.3f}{f1:>7.3f}"
      f"{base[grp == 'fa'].mean():>8.1%}{(base[grp == 'normal'] == 1).mean():>8.2%}")

for t1 in (0.5, 0.45, 0.55):
    for t2 in (0.20, 0.25, 0.30, 0.35, 0.40):
        pred = ((p_gnn > t1) | (ce < t2)).astype(int)
        prec, rec, f1 = metrics(pred)
        print(f"{f'GNN>{t1:.2f} OR CE<{t2:.2f}':<28}{prec:>7.3f}{rec:>7.3f}"
              f"{f1:>7.3f}{pred[grp == 'fa'].mean():>8.1%}"
              f"{(pred[grp == 'normal'] == 1).mean():>8.2%}")
