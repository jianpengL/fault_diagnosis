"""E1 阈值敏感性分析：C3（B5 Score + VRC）的 HSR-CPR 曲线。

背景：默认 theta_conf=0.9 全放过（幻觉 conf≈0.905 压线），0.91 又误杀
大量 level 3（CPR 0.068）。本脚本统计 level 0（幻觉）与 level 3（充分）
的 confidence 分布，扫 theta_conf 得到完整权衡曲线，判断是否存在
可用工作点——这决定 E1 能否给出"VRC 抑制幻觉"的正面结论。
"""
import sys

sys.path.insert(0, ".")

import numpy as np

from experiments.e1_hallucination import _experiment_params
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.metrics import (
    correct_pass_rate, hallucination_suppression_rate,
)
from src.vrc.certifier import certify

params = _experiment_params()
pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
levels = [s.sufficiency_level for s in pool]

donors_by_type: dict[str, list[str]] = {}
for s in pool:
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


confs: list[float] = []
kmins: list[int] = []
for s in pool:
    G = build_evidence_graph_from_sample(
        s, params, inject_hallucination=(s.sufficiency_level == 0),
        donor_contents=_cross_type(s))
    rep = certify(G, params)
    confs.append(float(rep.confidence))
    k = float(rep.k_min)
    kmins.append(int(k) if np.isfinite(k) else -1)      # inf=无翻转，记 -1

confs_a = np.array(confs)
lv = np.array(levels)

print("=== confidence 分布 ===")
for name, mask in (("level0(幻觉)", lv == 0), ("level3(充分)", lv == 3)):
    a = confs_a[mask]
    print(f"{name:<14} n={len(a):>5}  mean={a.mean():.4f}  "
          f"p10={np.percentile(a, 10):.4f}  p50={np.percentile(a, 50):.4f}  "
          f"p90={np.percentile(a, 90):.4f}")
print("\n=== k_min 分布 ===")
for name, mask in (("level0", lv == 0), ("level3", lv == 3)):
    k = np.array(kmins)[mask]
    vals, cnts = np.unique(k, return_counts=True)
    dist = ", ".join(f"{v}:{c/len(k):.1%}" for v, c in zip(vals, cnts))
    print(f"{name:<8} {dist}")

print("\n=== theta_conf 扫描（HSR / CPR）===")
print(f"{'theta':>7}{'HSR':>8}{'CPR':>8}")
for th in (0.88, 0.89, 0.90, 0.905, 0.91, 0.92, 0.93, 0.95, 0.96, 0.97):
    preds = ["SUFFICIENT" if c >= th else "INSUFFICIENT" for c in confs]
    hsr = hallucination_suppression_rate(preds, levels)
    cpr = correct_pass_rate(preds, levels)
    print(f"{th:>7.3f}{hsr:>8.3f}{cpr:>8.3f}")
