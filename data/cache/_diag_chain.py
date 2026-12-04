"""单样本全链路诊断：幻觉边 GNN 概率、score 变化、certify 判决依据。"""
import sys
sys.path.insert(0, ".")
from experiments.data.dataset import build_evidence_graph_from_sample, load_processed_samples
from experiments.e1_hallucination import _experiment_params
from src.gnn.inference import gnn_enhance_graph
from src.gnn.train import load_trained_gnn
from src.scoring.sufficiency import sufficiency_score, sufficiency_label
from src.vrc.certifier import certify

params = _experiment_params()
pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
donors_by_type = {}
for s in pool:
    key = f"{s.dataset}:{s.fault_type}"
    donors_by_type.setdefault(key, [])
    for spec in s.evidence_specs:
        if spec[3] == "supports":
            donors_by_type[key].append(spec[2])

def cross_donors(s):
    same = [v for k, v in donors_by_type.items()
            if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
    other = [v for k, v in donors_by_type.items() if not k.startswith(s.dataset + ":")]
    use = same if sum(map(len, same)) >= 10 else same + other
    return [c for lst in use for c in lst]

gnn = load_trained_gnn()
l0 = [s for s in pool if s.sufficiency_level == 0][:5]
for s in l0:
    G = build_evidence_graph_from_sample(s, params, inject_hallucination=True,
                                         donor_contents=cross_donors(s))
    score0 = sufficiency_score(G, params=params)
    G2, rep = gnn_enhance_graph(G, gnn)
    score1 = sufficiency_score(G2, params=params)
    r0 = certify(G, params)
    r1 = certify(G2, params)
    print(f"\n[{s.sample_id}] {s.dataset}:{s.fault_type} 边数={G.number_of_edges()}")
    print(f"  支持边数: 原始={len(G.supports())}  降权后={len(G2.supports())}")
    print(f"  score: {score0:.3f}->{score1:.3f}  label(Score)={sufficiency_label(score0, params)}")
    print(f"  certify 原始: label={r0.label} score={r0.score:.3f} k_min={r0.k_min} verdict={r0.verdict}")
    print(f"  certify GNN后: label={r1.label} score={r1.score:.3f} k_min={r1.k_min} verdict={r1.verdict}")
    print(f"  GNN 可疑边: {[(r.edge_id.split('_ev')[-1] if '_ev' in r.edge_id else r.edge_id[-8:], round(r.suspicious_prob, 3)) for r in rep]}")
