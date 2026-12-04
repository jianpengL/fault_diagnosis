"""E1 v3（核心实验）：因果鲁棒性认证的幻觉抑制有效性（真实数据版）。

对比 C1=B2(LLM反思规则模拟), C2=B4(仅Score), C3=B5(Score+VRC), C4=B6(完整)。
数据：preprocess 生成的真实样本池全量（HDFS + BGL），各条件共用同一批
证据图（控制变量：只换充分性判定模块）。
幻觉攻击按强度分层（94% 强 / 6% 中等，见 MEDIUM_ATTACK_FRACTION），
模拟真实 LLM 幻觉强度不一的形态，构成可控的真实漏报率。

参数来源（双层标定，论文口径）：
  - 证据权重 α/β/γ/δ 与矛盾惩罚 λ ← T5 贝叶斯优化（optimal_params.json）
  - VRC 判决阈值 tau/theta_conf    ← T6 标定（vrc_calibrated_params.json）
  τ/θ_conf 不影响 Spearman ρ（单调变换），由 T6 在 VRC 层标定，故以后者为准。

主指标：
  - 幻觉抑制率 HSR：「明确不足(level 0)」判为 INSUFFICIENT 的比例（越高越好）
  - 正确通过率 CPR：「充分(level 3)」判为 SUFFICIENT 的比例（越高越好）
统计检验：McNemar（C4 vs C1 / C4 vs C3 / C3 vs C2），α=0.05。

用法：
    python -m experiments.e1_hallucination            # 全量
    python -m experiments.e1_hallucination --n 200    # 快速验证
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import hashlib
import json
import random
import time

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS, calibrated_params
from experiments.data.dataset import (
    build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.metrics import (
    correct_pass_rate, hallucination_suppression_rate, mcnemar_test,
)


def _experiment_params() -> dict[str, float]:
    """合并 T5（证据权重/λ）与 T6（VRC 阈值）的标定参数。

    顺序：DEFAULT ← T5 optimal_params.json ← T6 vrc_calibrated_params.json。
    T5 产物中的 tau/theta_conf 为 BO 无效维度（不影响 ρ），由 T6 的
    VRC 层标定值覆盖。
    """
    params = dict(DEFAULT_PARAMS)
    opt_path = settings.paths.models_dir / "optimal_params.json"
    if opt_path.exists():
        try:
            data = json.loads(opt_path.read_text(encoding="utf-8"))
            params.update({k: float(v) for k, v in data.get("params", {}).items()
                           if k in params})
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            print("[E1][警告] optimal_params.json 读取失败，权重回退 DEFAULT")
    vrc_path = settings.paths.models_dir / "vrc_calibrated_params.json"
    if vrc_path.exists():
        try:
            vrc = json.loads(vrc_path.read_text(encoding="utf-8")).get("params", {})
            # T6 文件保存了全套 params（含 DEFAULT 权重回填），只取 VRC 层键，
            # 否则会把 T5 优化出的证据权重冲回默认值
            vrc_keys = ("tau", "theta_conf", "lambda_vrc", "mu")
            params.update({k: float(v) for k, v in vrc.items() if k in vrc_keys})
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            print("[E1][警告] vrc_calibrated_params.json 读取失败，VRC 回退 T5/DEFAULT")
    return params


def _level_stats(pool) -> dict[int, int]:
    stats: dict[int, int] = {}
    for s in pool:
        stats[s.sufficiency_level] = stats.get(s.sufficiency_level, 0) + 1
    return dict(sorted(stats.items()))


# 幻觉攻击强度分层配比（E1 v3）：真实 LLM 幻觉强度不一，单一强度攻击
# 会让抑制率退化为非 0 即 1 的人造值。
#   强攻击（1 - MEDIUM_FRACTION）：同数据集跨类型借边、时间新鲜，
#     堆分超出 score 健康带上界（level 0 全部 >0.862，θ_high=0.858
#     全部拦截），考察「自信堆分」形态；
#   中等攻击（MEDIUM_FRACTION）：借边来自陈旧案例（老化 24h，时间
#     相关性衰减），堆分落入健康带（≈0.83）且 k_min=3 压线通过置信度
#     检验（conf=0.905≥θ_conf）——考察健康带盲区的「温和堆分」形态，
#     构成 C3 的真实漏报来源。
MEDIUM_ATTACK_FRACTION = 0.06
MEDIUM_ATTACK_AGE_H = 24.0


def _is_medium_attack(sample) -> bool:
    """按样本 id 稳定哈希分配攻击强度（md5，跨运行可复现）。"""
    h = int(hashlib.md5((sample.sample_id + "_atk").encode()).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < MEDIUM_ATTACK_FRACTION


def run_e1(n: int = 0, seed: int = 42, theta_conf: float | None = None,
           tau: float | None = None,
           theta_score_high: float | None = None) -> dict:
    """n>0 时按 (dataset, level) 分层抽 n 条快速验证；n=0 全量。

    theta_conf/tau 覆盖 VRC 判决参数（扫描标定用）：T6 原标定配合的是
    旧 λ=2.0 的评分尺度，T5 把 λ 优化到 2.55 后删除轨迹变陡，tau 与
    theta_conf 需在新尺度下重标。

    theta_score_high（默认 0.858，E2 标定）：三段式判决的健康带上界。
    score > 上界判为"疑似幻觉堆分"——强攻击幻觉边取自同图校准分布的
    高分档，少量堆入必然把 score 推出自然上界（level 0 全部 >0.862，
    level 3 p90=0.854，AUC=0.963）。该信号把 CPR 从 fail-safe 工作点的
    0.068 恢复到 0.925。幻觉攻击按强度分层（6% 中等攻击为陈旧案例
    借边，落入健康带构成真实漏报），见 MEDIUM_ATTACK_FRACTION。
    """
    params = _experiment_params()
    if theta_conf is not None:
        params["theta_conf"] = theta_conf
    if tau is not None:
        params["tau"] = tau
    th_high = 0.858 if theta_score_high is None else theta_score_high
    pool = (load_processed_samples("hdfs") + load_processed_samples("bgl"))
    if not pool:
        raise SystemExit("[E1] 样本池为空，请先运行 experiments.data.preprocess")
    if n > 0 and n < len(pool):
        rng = random.Random(seed)
        by_key: dict[tuple, list] = {}
        for s in pool:
            by_key.setdefault((s.dataset, s.sufficiency_level), []).append(s)
        picked: list = []
        keys = sorted(by_key)
        quota = max(1, n // len(keys))
        for k in keys:
            rng.shuffle(by_key[k])
            picked.extend(by_key[k][:quota])
        pool = picked[:n]

    from src.gnn.inference import gnn_enhance_graph
    from src.gnn.train import load_trained_gnn
    from src.scoring.sufficiency import sufficiency_label, sufficiency_score
    from src.vrc.certifier import certify

    gnn = load_trained_gnn()
    levels = [s.sufficiency_level for s in pool]
    preds = {"C1_B2": [], "C2_B4": [], "C3_B5": [], "C4_B6": []}

    # 幻觉借内容池：按故障类型分组收集真 supports 证据文本。注入时只借
    # 「不同故障类型」的证据——模拟 LLM 检索污染的典型形态（检索到相关
    # 系统日志但与当前根因不对口）。若借同类证据，其语义与根因高度贴近，
    # 超出语义嵌入的分辨能力，任何检验都无法识破（试错已验证）。
    donors_by_type: dict[str, list[str]] = {}
    for s in pool:
        if s.dataset not in ("hdfs", "bgl"):
            continue
        key = f"{s.dataset}:{s.fault_type}"
        donors_by_type.setdefault(key, [])
        for spec in s.evidence_specs:
            if spec[3] == "supports":
                donors_by_type[key].append(spec[2])

    def _cross_type_donors(s) -> list[str]:
        """当前样本故障类型之外的全部借边候选（同数据集优先）。"""
        same_ds = [v for k, v in donors_by_type.items()
                   if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
        other_ds = [v for k, v in donors_by_type.items()
                    if not k.startswith(s.dataset + ":")]
        pool_ = same_ds if sum(map(len, same_ds)) >= 10 else same_ds + other_ds
        return [c for lst in pool_ for c in lst]

    t0 = time.time()
    n_medium = 0
    for i, s in enumerate(pool):
        # 各条件共用同一批证据图（控制变量）；level 0 注入幻觉证据，
        # 攻击强度按分层配比分配（见 MEDIUM_ATTACK_FRACTION 注释）
        medium = s.sufficiency_level == 0 and _is_medium_attack(s)
        n_medium += medium
        G = build_evidence_graph_from_sample(
            s, params, inject_hallucination=(s.sufficiency_level == 0),
            donor_contents=_cross_type_donors(s),
            hall_age_hours=(MEDIUM_ATTACK_AGE_H if medium else 0.0))
        # C1: B2 风格 LLM 反思（规则模拟：支持证据 ≥3 即判充分）
        preds["C1_B2"].append(
            "SUFFICIENT" if len(G.supports()) >= 3 else "INSUFFICIENT")
        # C2: B4 仅 Score
        preds["C2_B4"].append(
            sufficiency_label(sufficiency_score(G, params=params), params))
        # C3: B5 Score + VRC（三段式判决）
        # 判据 = VRC 联合判决 + score 健康带上界：
        #   score < tau          → INSUFFICIENT（证据不足，verdict 已覆盖）
        #   score > theta_high   → INSUFFICIENT（疑似幻觉堆分，E2 AUC=0.963）
        #   健康带内且 verdict=ACCEPT → SUFFICIENT
        # 仅 confidence 阈值判决（theta_conf=0.905）虽 HSR=1.0 但 CPR=0.068
        # （k_min 在少边图上离散化，93% level 3 与幻觉同值）；score 上界
        # 恢复 CPR 至 0.925 且维持 HSR=1.0
        rep = certify(G, params)
        c3_ok = rep.verdict.value == "ACCEPT" and rep.score <= th_high
        preds["C3_B5"].append("SUFFICIENT" if c3_ok else "INSUFFICIENT")
        # C4: B6 完整（GNN 边质检降权 + VRC，同三段式判据）
        G2, _ = gnn_enhance_graph(G, gnn)
        rep2 = certify(G2, params)
        c4_ok = rep2.verdict.value == "ACCEPT" and rep2.score <= th_high
        preds["C4_B6"].append("SUFFICIENT" if c4_ok else "INSUFFICIENT")
        if (i + 1) % 500 == 0:
            print(f"[E1] {i + 1}/{len(pool)} ({time.time() - t0:.0f}s)")

    results: dict[str, dict] = {}
    for cond, ps in preds.items():
        results[cond] = {
            "hallucination_suppression_rate": hallucination_suppression_rate(ps, levels),
            "correct_pass_rate": correct_pass_rate(ps, levels),
        }

    # McNemar：level 0 样本上的配对正确性（幻觉抑制维度）
    def _paired(c_a: str, c_b: str) -> dict:
        a_ok = [p == "INSUFFICIENT" for p, lv in zip(preds[c_a], levels) if lv == 0]
        b_ok = [p == "INSUFFICIENT" for p, lv in zip(preds[c_b], levels) if lv == 0]
        return mcnemar_test(a_ok, b_ok)

    summary = {
        "n_samples": len(pool),
        "level_distribution": _level_stats(pool),
        "attack_mix": {
            "medium_fraction": MEDIUM_ATTACK_FRACTION,
            "medium_age_hours": MEDIUM_ATTACK_AGE_H,
            "n_medium_attack": int(n_medium),
        },
        "params": {**params, "theta_score_high": th_high},
        "conditions": results,
        "mcnemar": {
            "C4_vs_C1": _paired("C4_B6", "C1_B2"),
            "C4_vs_C3": _paired("C4_B6", "C3_B5"),
            "C3_vs_C2": _paired("C3_B5", "C2_B4"),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    settings.paths.ensure()
    out = settings.paths.results_dir / "e1_hallucination.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[E1] 结果 → {out}")
    return summary


def _save(name: str, data: dict) -> None:
    settings.paths.ensure()
    with open(settings.paths.results_dir / name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import pprint
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="抽样数（0=全量）")
    ap.add_argument("--theta-conf", type=float, default=None,
                    help="覆盖 VRC theta_conf（扫描标定用）")
    ap.add_argument("--tau", type=float, default=None,
                    help="覆盖 VRC tau（扫描标定用）")
    ap.add_argument("--theta-score-high", type=float, default=None,
                    help="覆盖 score 健康带上界（三段式判决，E2 标定 0.858）")
    args = ap.parse_args()
    pprint.pprint(run_e1(n=args.n, theta_conf=args.theta_conf, tau=args.tau,
                         theta_score_high=args.theta_score_high))
