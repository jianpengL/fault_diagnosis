"""诊断 GNN 对幻觉借边的可疑概率。"""
import sys
sys.path.insert(0, ".")
from experiments.data.dataset import build_evidence_graph_from_sample, load_processed_samples
from experiments.e1_hallucination import _experiment_params
from src.gnn.inference import gnn_enhance_graph
from src.gnn.train import load_trained_gnn

params = _experiment_params()
print("params:", {k: round(v, 3) for k, v in params.items()})
pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
donors = {"hdfs": [], "bgl": []}
for s in pool:
    for spec in s.evidence_specs:
        if spec[3] == "supports":
            donors[s.dataset].append(spec[2])

gnn = load_trained_gnn()
l0 = [s for s in pool if s.sufficiency_level == 0][:8]
for s in l0:
    G = build_evidence_graph_from_sample(
        s, params, inject_hallucination=True,
        donor_contents=donors.get(s.dataset) or None)
    G2, rep = gnn_enhance_graph(G, gnn)
    print(f"\n[{s.sample_id}] level=0 边数={G.number_of_edges()}")
    for r in rep:
        print(f"  可疑边 {r.edge_id}: p={r.suspicious_prob:.3f} w {r.original_weight:.3f}->{r.new_weight:.3f}")
    if not rep:
        # 打印 GNN 对全部边的原始概率
        from src.gnn.dataset import prepare_graph_data
        import torch
        x, ei, ea, eids = prepare_graph_data(G2)
        with torch.no_grad():
            probs = gnn(torch.from_numpy(x), torch.from_numpy(ei), torch.from_numpy(ea))
        for eid, p in zip(eids, probs.numpy()):
            print(f"  全边 {eid}: p={p:.3f}")
        break
