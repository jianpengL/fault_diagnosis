"""按充分性等级统计 score 分布，评估 tau 可分性。"""
import sys
sys.path.insert(0, ".")
import numpy as np
from experiments.data.dataset import build_evidence_graph_from_sample, load_processed_samples
from experiments.e1_hallucination import _experiment_params
from src.scoring.sufficiency import sufficiency_score

params = _experiment_params()
pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
by_level = {0: [], 1: [], 2: [], 3: []}
for s in pool:
    G = build_evidence_graph_from_sample(s, params)
    by_level[s.sufficiency_level].append(sufficiency_score(G, params=params))

print("level  n     p10    p25    p50    p75    p90   mean")
for lv, arr in sorted(by_level.items()):
    a = np.array(arr)
    print(f"{lv}  {len(a):5d}  {np.percentile(a,10):.3f}  {np.percentile(a,25):.3f}"
          f"  {np.percentile(a,50):.3f}  {np.percentile(a,75):.3f}"
          f"  {np.percentile(a,90):.3f}  {a.mean():.3f}")

# 可分性：level0 p90 与 level3 p10 的间隙
lo = np.percentile(by_level[0], 90)
hi = np.percentile(by_level[3], 10)
print(f"\nlevel0-p90 = {lo:.3f}, level3-p10 = {hi:.3f}")
print("存在分离带" if lo < hi else "分布重叠——tau 无法完美区分 0/3")
