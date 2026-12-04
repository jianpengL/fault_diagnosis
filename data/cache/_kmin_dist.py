"""统计 level 3 样本 k_min 分布与支持边结构（tau=0.55, theta=0.91）。"""
import sys
sys.path.insert(0, ".")
import collections
from experiments.data.dataset import build_evidence_graph_from_sample, load_processed_samples
from experiments.e1_hallucination import _experiment_params
from src.vrc.certifier import certify

params = _experiment_params()
params["tau"] = 0.55
params["theta_conf"] = 0.91
pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
l3 = [s for s in pool if s.sufficiency_level == 3][:150]
kmins = collections.Counter()
n_support_dist = collections.Counter()
for s in l3:
    G = build_evidence_graph_from_sample(s, params)
    rep = certify(G, params)
    k = rep.k_min
    k = "inf" if k == float("inf") else int(k)
    kmins[k] += 1
    n_support_dist[len(G.supports())] += 1

print("level3 k_min 分布:", dict(sorted(kmins.items(), key=lambda x: str(x[0]))))
print("level3 支持边数分布:", dict(sorted(n_support_dist.items())))

# 看一个 k_min=3 的样本轨迹
for s in l3:
    G = build_evidence_graph_from_sample(s, params)
    rep = certify(G, params)
    if rep.k_min == 3:
        ws = sorted(w for _, _, w in G.supports())
        print(f"\n样本 {s.sample_id}: 支持边 {[round(w,3) for w in ws]}")
        print(f"  k_min=3 删除轨迹: {[round(x,3) for x in rep.scores_trace]}")
        break
