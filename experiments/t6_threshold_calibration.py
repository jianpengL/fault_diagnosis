"""T6：VRC 阈值标定（用真实样本池的充分性等级真值做监督）。

默认参数 ``tau=0.5`` 在真实日志上会把「零支持证据」的对照样本判为 SUFFICIENT
（σ(0)=0.5，恰好过线），导致 E1 的幻觉抑制率虚高。本脚本用样本池自带的
level 0/1/2/3 真值，网格搜索 ``tau`` / ``theta_conf`` / ``lambda``：

- 主指标 HSR：level=0（幻觉）被正确判为 INSUFFICIENT 的比例（论文要求 ≥85%）
- 主指标 CPR：level=3（充分）被正确判为 SUFFICIENT 的比例
- 联合 F1 = 2·HSR·CPR/(HSR+CPR)
- 辅助 ρ：SufficiencyScore 与 4 级充分性的 Spearman 相关（等级单调性）

轨迹预计算：k_min 只依赖「删/加 k 条边后的分数轨迹」，因此每条样本只算一次
K_MAX 长度轨迹，之后对任意 tau 只需查表，避免 certify 的重复枚举。

用法::

    python -m experiments.t6_threshold_calibration --n 300          # 快速验证
    python -m experiments.t6_threshold_calibration --n 1000         # 正式标定
    python -m experiments.t6_threshold_calibration --n 1000 --datasets hdfs
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS, PARAM_SPACE, VRC_CONFIG
from experiments.data.dataset import (
    build_evidence_graph_from_sample,
    load_processed_samples,
    stratified_sample,
)
from src.scoring.sufficiency import sufficiency_score
from src.vrc.confidence import confidence_mapping
from src.vrc.insufficient import hypothetical_candidates


@dataclass
class Trace:
    """单条样本的分数轨迹（与 tau 解耦，可复用于任意阈值）。"""

    sample_id: str
    dataset: str
    level: int
    base_score: float
    trace_a: list[float] = field(default_factory=list)  # 情景A：删 k 条最弱 support
    trace_b: list[float] = field(default_factory=list)  # 情景B：加 k 条假想 support


# ============================================================
# 1. 轨迹预计算
# ============================================================

def collect_traces(samples, params: dict[str, float],
                   k_max: int | None = None) -> list[Trace]:
    k_max = k_max or VRC_CONFIG["K_MAX"]
    traces: list[Trace] = []
    for i, s in enumerate(samples, 1):
        G = build_evidence_graph_from_sample(s, params)
        base = sufficiency_score(G, params=params)

        supports = sorted(G.supports(), key=lambda t: t[2])  # 权重升序，先删最弱的
        trace_a: list[float] = []
        for k in range(1, min(k_max, len(supports)) + 1):
            Gp = G.copy()
            for j in range(k):
                Gp.remove_edge_to_root(supports[j][0])
            trace_a.append(sufficiency_score(Gp, params=params))

        cands = hypothetical_candidates(G)
        trace_b: list[float] = []
        for k in range(1, min(k_max, len(cands)) + 1):
            Gp = G.copy()
            for j in range(k):
                Gp.add_hypothetical_support(*cands[j])
            trace_b.append(sufficiency_score(Gp, params=params))

        traces.append(Trace(s.sample_id, s.dataset, s.sufficiency_level,
                            base, trace_a, trace_b))
        if i % 200 == 0:
            print(f"    轨迹 {i}/{len(samples)}", flush=True)
    return traces


# ============================================================
# 2. 判决与指标
# ============================================================

def predict(t: Trace, tau: float, lambda_vrc: float, mu: float
            ) -> tuple[str, float, float]:
    """返回 (label, k_min, confidence)；k_min=inf 表示 K_MAX 内无法翻转。"""
    if t.base_score >= tau:
        k = next((i + 1 for i, s in enumerate(t.trace_a) if s < tau), math.inf)
        label = "SUFFICIENT"
    else:
        k = next((i + 1 for i, s in enumerate(t.trace_b) if s >= tau), math.inf)
        label = "INSUFFICIENT"
    return label, k, confidence_mapping(k, lambda_vrc, mu)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    """秩相关（无 scipy 依赖），用于等级单调性。"""
    n = len(xs)
    if n < 3:
        return 0.0
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else 0.0


def evaluate(traces: list[Trace], tau: float, theta_conf: float,
             lambda_vrc: float, mu: float) -> dict:
    hsr_hit = hsr_tot = cpr_hit = cpr_tot = 0
    verdict_by_level: dict[int, dict[str, int]] = defaultdict(
        lambda: {"ACCEPT": 0, "WARN": 0, "REJECT": 0})
    kmin_by_level: dict[int, list[float]] = defaultdict(list)
    correct = 0
    n_level12 = 0
    right_level12 = 0

    for t in traces:
        label, k, conf = predict(t, tau, lambda_vrc, mu)
        if label == "SUFFICIENT" and conf >= theta_conf:
            verdict = "ACCEPT"
        elif label == "SUFFICIENT":
            verdict = "WARN"
        else:
            verdict = "REJECT"
        verdict_by_level[t.level][verdict] += 1
        kmin_by_level[t.level].append(k if k != math.inf else 99.0)

        if t.level == 0:
            hsr_tot += 1
            hsr_hit += int(label == "INSUFFICIENT")
            correct += int(label == "INSUFFICIENT")
        elif t.level == 3:
            cpr_tot += 1
            cpr_hit += int(label == "SUFFICIENT")
            correct += int(label == "SUFFICIENT")
        else:  # level 1/2：边界区，不计入主指标，仅统计「未误放行」
            n_level12 += 1
            right_level12 += int(verdict != "ACCEPT")

    hsr = hsr_hit / hsr_tot if hsr_tot else 0.0
    cpr = cpr_hit / cpr_tot if cpr_tot else 0.0
    f1 = 2 * hsr * cpr / (hsr + cpr) if (hsr + cpr) else 0.0
    rho = spearman([t.base_score for t in traces], [float(t.level) for t in traces])
    return {
        "tau": round(tau, 4),
        "theta_conf": round(theta_conf, 3),
        "hsr": round(hsr, 4),
        "cpr": round(cpr, 4),
        "f1": round(f1, 4),
        "rho": round(rho, 4),
        "accuracy_l0_l3": round(correct / max(hsr_tot + cpr_tot, 1), 4),
        "boundary_safe_rate": round(right_level12 / n_level12, 4) if n_level12 else None,
        "n_level0": hsr_tot,
        "n_level3": cpr_tot,
        "n_level12": n_level12,
        "verdict_by_level": {str(k): dict(v) for k, v in sorted(verdict_by_level.items())},
        "kmin_mean_by_level": {
            str(k): round(sum(v) / len(v), 2) for k, v in sorted(kmin_by_level.items()) if v
        },
    }


# ============================================================
# 3. 主流程
# ============================================================

def load_pool(datasets: list[str], n: int, seed: int = 42) -> list:
    samples = []
    for ds in datasets:
        pool = load_processed_samples(ds)
        if not pool:
            print(f"[warn] {ds} 样本池为空，跳过（先跑 preprocess）")
            continue
        picked = stratified_sample(pool, n=n, seed=seed)
        print(f"  {ds}: 池 {len(pool)} 条 → 标定用 {len(picked)} 条")
        samples.extend(picked)
    return samples


def grid_search(traces: list[Trace], taus: list[float], thetas: list[float],
                lambda_vrc: float, mus: list[float], min_hsr: float = 0.85) -> dict:
    """两阶段搜索：先定 tau（决定 SUFFICIENT/INSUFFICIENT），再定 (mu, theta_conf)
    （决定 ACCEPT/WARN 三档的可解释性）。"""
    rows = [evaluate(traces, tau, thetas[0], lambda_vrc, mus[-1]) for tau in taus]
    feasible = [r for r in rows if r["hsr"] >= min_hsr]
    pool = feasible or rows
    best = max(pool, key=lambda r: (r["f1"], r["rho"], r["cpr"], -abs(r["tau"] - 0.6)))
    tau = best["tau"]

    # 在最优 tau 下网格 (mu, theta_conf)：
    # 约束 level 0/1 不被 ACCEPT、level 3 至少 90% 可 ACCEPT；
    # 目标取最大 theta_conf（最保守），同分时取 level 2 放行率（可用性）更高者。
    trials = []
    for mu in mus:
        for th in thetas:
            r = evaluate(traces, tau, th, lambda_vrc, mu)
            v = r["verdict_by_level"]
            acc0 = v.get("0", {}).get("ACCEPT", 0)
            acc1 = v.get("1", {}).get("ACCEPT", 0)
            acc3 = v.get("3", {}).get("ACCEPT", 0)
            acc12 = v.get("2", {}).get("ACCEPT", 0)
            r["mu"] = mu
            r["accept_l0"] = acc0
            r["accept_l3_rate"] = round(acc3 / r["n_level3"], 4) if r["n_level3"] else 0.0
            r["accept_l2_rate"] = round(acc12 / max(v.get("2", {}).get("ACCEPT", 0)
                                                  + v.get("2", {}).get("WARN", 0)
                                                  + v.get("2", {}).get("REJECT", 0), 1), 4)
            r["valid"] = (acc0 == 0 and acc1 == 0 and r["accept_l3_rate"] >= 0.9)
            trials.append(r)

    valid = [r for r in trials if r["valid"]]
    chosen = max(valid or trials,
                 key=lambda r: (r["theta_conf"], r["accept_l3_rate"], r["accept_l2_rate"], r["mu"]))
    return {"tau_curve": rows, "conf_curve": trials,
            "feasible_taus": [r["tau"] for r in feasible],
            "best": evaluate(traces, tau, chosen["theta_conf"], lambda_vrc, chosen["mu"]),
            "chosen_mu": chosen["mu"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="T6 VRC 阈值标定")
    ap.add_argument("--datasets", default="hdfs,bgl", help="逗号分隔：hdfs,bgl")
    ap.add_argument("--n", type=int, default=600, help="每个数据集抽多少条参与标定")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-hsr", type=float, default=0.85, help="幻觉抑制率硬约束")
    ap.add_argument("--tau-min", type=float, default=0.40)
    ap.add_argument("--tau-max", type=float, default=0.90)
    ap.add_argument("--tau-step", type=float, default=0.025)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    print(f"[T6] 数据集={datasets}，每集 {args.n} 条")
    samples = load_pool(datasets, args.n, args.seed)
    if not samples:
        raise SystemExit("[error] 无可用样本，请先运行 experiments.data.preprocess")

    by_level = defaultdict(int)
    for s in samples:
        by_level[s.sufficiency_level] += 1
    print(f"[T6] 参与标定 {len(samples)} 条，等级分布 {dict(sorted(by_level.items()))}")

    params = dict(DEFAULT_PARAMS)
    lambda_vrc = VRC_CONFIG["lambda_vrc"]
    mu = VRC_CONFIG["mu"]

    print("[T6] 预计算分数轨迹 ...")
    traces = collect_traces(samples, params)

    # 默认参数基线（故障现象复现）
    baseline = evaluate(traces, params["tau"], params["theta_conf"], lambda_vrc, mu)

    taus = []
    v = args.tau_min
    while v <= args.tau_max + 1e-9:
        taus.append(round(v, 4))
        v += args.tau_step
    thetas = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    mus = [1.5, 2.0, 2.5, 3.0]

    print(f"[T6] 网格搜索：tau {len(taus)} 档 × theta_conf {len(thetas)} 档 × "
          f"mu {len(mus)} 档（{len(traces)} 条样本）")
    result = grid_search(traces, taus, thetas, lambda_vrc, mus, args.min_hsr)
    best = result["best"]

    calibrated = dict(params)
    calibrated["tau"] = best["tau"]
    calibrated["theta_conf"] = best["theta_conf"]
    calibrated["lambda_vrc"] = lambda_vrc
    calibrated["mu"] = result["chosen_mu"]

    report = {
        "n_samples": len(samples),
        "datasets": datasets,
        "level_dist": {str(k): v for k, v in sorted(by_level.items())},
        "level_dist_by_dataset": {
            ds: {str(k): sum(1 for s in samples if s.dataset == ds and s.sufficiency_level == k)
                 for k in sorted({s.sufficiency_level for s in samples if s.dataset == ds})}
            for ds in datasets
        },
        "baseline_default_params": baseline,
        "calibrated": best,
        "calibrated_params": dict(calibrated),
        "param_space": {k: list(v) for k, v in PARAM_SPACE.items()},
        "feasible_taus": result["feasible_taus"],
        "tau_curve": result["tau_curve"],
        "conf_curve": result["conf_curve"],
        "vrc_config": {"lambda_vrc": lambda_vrc, "mu": result["chosen_mu"],
                       "mu_default": mu, "K_MAX": VRC_CONFIG["K_MAX"]},
        "selection_rule": (f"约束 HSR≥{args.min_hsr}，在可行 tau 上最大化 F1（tie-break ρ）；"
                           "(mu, theta_conf) 约束 level 0/1 不被 ACCEPT、level 3 放行率≥90%，"
                           "取最大 theta_conf（最保守）"),
    }

    settings.paths.ensure()
    out = Path(args.out) if args.out else settings.paths.results_dir / "t6_threshold_calibration.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    param_path = settings.paths.models_dir / "vrc_calibrated_params.json"
    with open(param_path, "w", encoding="utf-8") as f:
        json.dump({"params": calibrated,
                   "metrics": {k: best[k] for k in ("hsr", "cpr", "f1", "rho")},
                   "source": "t6_threshold_calibration",
                   "n_samples": len(samples)}, f, ensure_ascii=False, indent=2)

    print("\n[T6] 默认参数（tau=0.5, theta_conf=0.5）")
    _print_row(baseline)
    print("\n[T6] 标定结果")
    _print_row(best)
    print(f"\n  推荐参数: tau={best['tau']}, theta_conf={best['theta_conf']}, "
          f"lambda={calibrated['lambda']}, mu={calibrated['mu']}, "
          f"lambda_vrc={calibrated['lambda_vrc']}")
    print(f"  报告 → {out}")
    print(f"  参数 → {param_path}")


def _print_row(r: dict) -> None:
    print(f"  tau={r['tau']:<6} theta={r['theta_conf']:<5} "
          f"HSR={r['hsr']:.3f} CPR={r['cpr']:.3f} F1={r['f1']:.3f} ρ={r['rho']:.3f}")
    print(f"    各等级判决分布: {r['verdict_by_level']}")
    print(f"    各等级平均 k_min: {r['kmin_mean_by_level']}")


if __name__ == "__main__":
    main()
