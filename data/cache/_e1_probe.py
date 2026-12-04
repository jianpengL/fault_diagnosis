"""E1 探针 v3：陈旧案例借边（老化幻觉）在 C3 三段式判决下的逃逸率。"""
import sys

sys.path.insert(0, ".")

import numpy as np

from experiments.e1_hallucination import _experiment_params
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from src.vrc.certifier import certify

params = _experiment_params()
all_samples = load_processed_samples("hdfs") + load_processed_samples("bgl")
pool = [s for s in all_samples if s.sufficiency_level == 0]
print(f"level0 n={len(pool)}")

donors_by_type: dict[str, list[str]] = {}
for s in all_samples:
    key = f"{s.dataset}:{s.fault_type}"
    donors_by_type.setdefault(key, [])
    for spec in s.evidence_specs:
        if spec[3] == "supports":
            donors_by_type[key].append(spec[2])


def _cross_type(s) -> list[str]:
    same = [v for k, v in donors_by_type.items()
            if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
    other = [v for k, v in donors_by_type.items()
             if not k.startswith(s.dataset + ":")]
    pick = same if sum(map(len, same)) >= 10 else same + other
    return [c for lst in pick for c in lst]


for age in (6.0, 12.0, 24.0):
    esc = 0
    sc_l, cf_l = [], []
    for s in pool:
        G = build_evidence_graph_from_sample(
            s, params, inject_hallucination=True,
            donor_contents=_cross_type(s), hall_age_hours=age)
        rep = certify(G, params)
        sc_l.append(rep.score)
        cf_l.append(rep.confidence)
        if rep.verdict.value == "ACCEPT" and rep.score <= 0.858:
            esc += 1
    sc = np.array(sc_l)
    cf = np.array(cf_l)
    n = len(pool)
    print(f"\n== age={age}h: 逃逸 {esc}/{n} = {esc / n:.3f}")
    print(f"  score p10={np.percentile(sc,10):.3f} p50={np.percentile(sc,50):.3f} "
          f"p90={np.percentile(sc,90):.3f}")
    print(f"  conf  p10={np.percentile(cf,10):.3f} p50={np.percentile(cf,50):.3f} "
          f"p90={np.percentile(cf,90):.3f}")
