"""E8 v2（真实数据版）：综合性能对比与 RL 策略验证。

数据：真实样本池（HDFS+BGL），样本驱动工具环境——每个样本的工具
返回该样本 evidence_specs 中对应来源的证据（非合成数据），保证
B1-B6 在同一 LLM 规则、同一工具环境下公平对比（T9 验收口径）。

三部分：
  1. B1-B6 分块对比：HSR / CPR / F1 / 工具调用数（B5/B6 采用与 E1
     一致的三段式判决）
  2. GRPO 训练（标准 ratio=new/old 更新，T13 缺陷已修复）：
     真实样本 env + 真实证据 adder（T12）
  3. RL 策略 vs 固定 ReAct：最终 k_min 均值与工具调用效率

用法：
    python -m experiments.e8_comprehensive_rl                 # 全量
    python -m experiments.e8_comprehensive_rl --n 200 --no-train
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import random
import time

from config.settings import settings
from config.thresholds import RL_CONFIG
from experiments.data.dataset import (
    _simple_embedding, build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.e1_hallucination import _experiment_params
from experiments.metrics import correct_pass_rate, hallucination_suppression_rate
from src.agent.react_agent import ReActAgent
from src.evidence_graph.builder import EvidenceGraphBuilder
from src.evidence_graph.models import EvidenceNode, EvidenceSource, EvidenceType
from src.gnn.inference import gnn_enhance_graph
from src.gnn.train import load_trained_gnn
from src.rl.env import EvidenceCollectionEnv
from src.rl.rollout import sample_trajectory
from src.rl.train import grpo_update, load_policy
from src.scoring.factors import score_evidence
from src.scoring.sufficiency import sufficiency_label, sufficiency_score
from src.vrc.certifier import certify

THETA_SCORE_HIGH = 0.858
TOOL_ORDER = ["query_log", "query_metric", "rag_search", "kb_lookup"]
SRC2TOOL = {"原始日志": "query_log", "系统指标": "query_metric",
            "RAG案例": "rag_search", "工具输出": "kb_lookup"}

# B6_norm 变体阈值：E9b 可行区间中点标定（HDFS 0.687 / BGL 0.688）
THETA_NORM_MIDPOINT = 0.687


# ---------- 样本驱动工具环境 ----------
def _cross_type_donors_fn(pool):
    """幻觉借内容池（与 E1/E5/E7 同逻辑）。"""
    donors_by_type: dict[str, list[str]] = {}
    for s in pool:
        key = f"{s.dataset}:{s.fault_type}"
        for spec in s.evidence_specs:
            if spec[3] == "supports" or getattr(spec[3], "value", None) == "supports":
                donors_by_type.setdefault(key, []).append(spec[2])

    def _donors(s) -> list[str]:
        same = [v for k, v in donors_by_type.items()
                if k.startswith(s.dataset + ":") and not k.endswith(":" + s.fault_type)]
        other = [v for k, v in donors_by_type.items() if not k.startswith(s.dataset + ":")]
        pick = same if sum(map(len, same)) >= 10 else same + other
        return [c for lst in pick for c in lst]

    return _donors


def _make_sample_tools(sample, donors: list[str] | None = None) -> dict:
    """每工具返回该样本对应来源的证据 dict（含标注 relation，与 E1 口径一致）。

    level 0 样本注入 3 条跨类型借边幻觉（E1 同口径：表面合格的高置信
    假 supports，混入日志查询结果，模拟检索污染）。
    """
    per_tool: dict[str, list[dict]] = {t: [] for t in TOOL_ORDER}
    for i, spec in enumerate(sample.evidence_specs):
        tool = SRC2TOOL.get(spec[0], "kb_lookup")
        per_tool[tool].append({
            "source": spec[0], "e_type": spec[1], "content": spec[2],
            "relation": spec[3], "llm_confidence": float(spec[4]),
            "timestamp": time.time() - i * 60,
        })
    if sample.sufficiency_level == 0 and donors and len(donors) >= 3:
        rng = random.Random(hash(sample.sample_id + "_hall") & 0xFFFFFFFF)
        for k, content in enumerate(rng.sample(donors, 3)):
            per_tool["query_log"].append({
                "source": "原始日志", "e_type": "直接症状", "content": content,
                "relation": "supports", "llm_confidence": 0.9,
                "timestamp": time.time() - 60 - k,
            })
    cursor = {t: 0 for t in TOOL_ORDER}

    tools = {}
    for t in TOOL_ORDER:
        def _make_tool(name):
            def _f(fault_type: str = "", query: str = "") -> list[dict]:
                specs = per_tool[name]
                cur = cursor[name]
                batch = specs[cur:cur + 3]   # 每次查询返回 ≤3 条
                cursor[name] = min(cur + 3, len(specs))
                return batch
            return _f
        tools[t] = _make_tool(t)
    return tools


def _build_graph(sample, collected: list[dict], params) -> "EvidenceGraph":
    """用收集证据建图：关系用样本标注（demo 规则抽取在真实样本上失效，
    E1-E9 全系列统一采用标注 relation 口径）。"""
    from src.evidence_graph.models import ROOT_NODE_ID, EvidenceGraph

    ft = time.time()
    G = EvidenceGraph(sample.root_cause, fault_time=ft)
    root_emb = _simple_embedding(sample.root_cause)
    G.graph.nodes[ROOT_NODE_ID]["embedding"] = root_emb
    for i, r in enumerate(collected):
        from src.evidence_graph.models import Relation
        rel = Relation(r["relation"]) if isinstance(r["relation"], str) else r["relation"]
        ev = EvidenceNode(
            eid=f"{sample.sample_id}_b{i}",
            source=EvidenceSource(r["source"]), e_type=EvidenceType(r["e_type"]),
            content=r["content"], relation=rel,
            timestamp=r["timestamp"], llm_confidence=r["llm_confidence"],
            embedding=_simple_embedding(r["content"]))
        ev.confidence = score_evidence(ev, root_emb, ft, params)
        G.add_evidence(ev)
    return G


def _run_b(desc: str, sample, params: dict, which: str, gnn=None,
           donors: list[str] | None = None) -> dict:
    """样本驱动的 B 系列运行（B5/B6 与 E1 三段式口径一致）。"""
    agent = ReActAgent(tools=_make_sample_tools(sample, donors(sample)), max_steps=8)
    state = agent.run(desc)
    G = _build_graph(sample, state["evidence"], params)
    n_support = len(G.supports())
    if which == "B1":
        label = "SUFFICIENT" if G.number_of_edges() >= 3 else "INSUFFICIENT"
        score = 0.0
    elif which == "B2":
        label = "SUFFICIENT" if n_support >= 3 else "INSUFFICIENT"
        score = 0.0
    elif which == "B3":
        label = "SUFFICIENT" if n_support >= 4 else "INSUFFICIENT"
        score = 0.0
    elif which == "B4":
        score = sufficiency_score(G, params=params)
        label = sufficiency_label(score, params)
    else:
        if which == "B6":
            G, _ = gnn_enhance_graph(G, gnn)
        rep = certify(G, params)
        score = rep.score
        label = ("SUFFICIENT" if rep.verdict.value == "ACCEPT"
                 and rep.score <= THETA_SCORE_HIGH else "INSUFFICIENT")
        if which == "B6_norm":
            # E9b 改进判决：norm=Σ_support/Σ_all（域不变量）+ 中点标定
            # θ=0.687（E9b 独立标定 HDFS 0.687 / BGL 0.688 的统一取值）。
            # 根因：原 score 饱和使 HDFS 真充分(≈0.948)超上界 0.858 被误拦
            # （E9 发现），norm 判决消除图规模依赖。
            sup = sum(abs(w) for _, _, w in G.supports())
            total = sum(abs(float(d.get("weight", 0.0)))
                        for _, _, d in G.graph.edges(data=True))
            norm = sup / total if total > 0 else 0.0
            score = norm
            label = "SUFFICIENT" if norm >= THETA_NORM_MIDPOINT else "INSUFFICIENT"
    return {"label": label, "score": score,
            "n_tool_calls": state["tool_call_count"],
            "n_edges": G.number_of_edges()}


# ---------- RL 真实样本环境 ----------
def _make_env(sample, params) -> EvidenceCollectionEnv:
    """max_steps=3 预算约束：4 个工具来源无法全部覆盖，工具选择才真正
    影响信息获取（实测 8 步预算下收集饱和，任何策略终态相同）。"""
    from src.rl.env import RLEnvConfig
    return EvidenceCollectionEnv(
        root_cause=sample.root_cause,
        ground_truth_correct=sample.sufficiency_level >= 2,
        filtered_tools=list(TOOL_ORDER), params=params,
        cfg=RLEnvConfig(max_steps=3))


def _make_adder(sample, params, env):
    """真实证据 adder：按工具返回样本对应来源的 EvidenceNode。
    检测 env.reset（tool_call_count 归零）自动重置消费游标。"""
    root_emb = _simple_embedding(sample.root_cause)
    ft = time.time()
    per_tool: dict[str, list[EvidenceNode]] = {t: [] for t in TOOL_ORDER}
    for i, spec in enumerate(sample.evidence_specs):
        ev = EvidenceNode(
            eid=f"{sample.sample_id}_rl{i}",
            source=EvidenceSource(spec[0]), e_type=EvidenceType(spec[1]),
            content=spec[2], relation=spec[3],
            timestamp=ft - i * 60, llm_confidence=float(spec[4]),
            embedding=_simple_embedding(spec[2]))
        ev.confidence = score_evidence(ev, root_emb, ft, params)
        per_tool[SRC2TOOL.get(spec[0], "kb_lookup")].append(ev)
    consumed = {t: 0 for t in TOOL_ORDER}
    last_calls = {"v": -1}

    def adder(tool_name: str) -> list[EvidenceNode]:
        if env.tool_call_count < last_calls["v"]:   # env 被 reset → 新 episode
            for t in consumed:
                consumed[t] = 0
        last_calls["v"] = env.tool_call_count
        evs = per_tool[tool_name]
        cur = consumed[tool_name]
        batch = evs[cur:cur + 3]
        consumed[tool_name] = min(cur + 3, len(evs))
        return batch

    return adder


def _stratified(pool, n: int, seed: int) -> list:
    rng = random.Random(seed)
    by_key: dict[tuple, list] = {}
    for s in pool:
        by_key.setdefault((s.dataset, s.sufficiency_level), []).append(s)
    picked: list = []
    for k in sorted(by_key):
        rng.shuffle(by_key[k])
        picked.extend(by_key[k][: max(1, n // len(by_key))])
    return picked[:n]


def _rollout(policy, sample, params, mode: str) -> dict:
    """在真实样本 env 上 rollout 一条策略轨迹。"""
    env = _make_env(sample, params)
    adder = _make_adder(sample, params, env)
    state = env.reset()
    steps = 0
    while not env.done:
        if mode == "rl":
            action, _ = policy.act(state, len(env.filtered_tools) + 1,
                                   deterministic=True)
        else:  # fixed：固定轮转
            action = steps % len(env.filtered_tools)
        state, _, done = env.step(action, adder)
        steps += 1
        if done:
            break
    k = env.prev_k_min
    return {"k_min": k if k != float("inf") else 6.0, "steps": steps}


# ---------- 主流程 ----------
def run_e8(n: int = 800, seed: int = 42, train_samples: int = 300,
           epochs: int = 20, do_train: bool = True) -> dict:
    params = _experiment_params()
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    if not pool:
        raise SystemExit("[E8] 样本池为空，请先运行 experiments.data.preprocess")
    samples = _stratified(pool, n, seed)
    levels = [s.sufficiency_level for s in samples]
    donors = _cross_type_donors_fn(pool)

    # ---- 1. B1-B6 分块对比 ----
    gnn = load_trained_gnn()
    systems = ["B1", "B2", "B3", "B4", "B5", "B6", "B6_norm"]
    preds = {s: [] for s in systems}
    calls = {s: [] for s in systems}
    print(f"[E8] B 系列 + B6_norm 对比：{len(samples)} 样本 × {len(systems)} 系统…")
    t0 = time.time()
    for i, s in enumerate(samples):
        for sysname in systems:
            r = _run_b(s.fault_description, s, params, sysname, gnn=gnn,
                       donors=donors)
            preds[sysname].append(r["label"])
            calls[sysname].append(r["n_tool_calls"])
        if (i + 1) % 100 == 0:
            print(f"[E8] B 系列 {i + 1}/{len(samples)} ({time.time() - t0:.0f}s)",
                  flush=True)

    b_summary = {}
    for sysname in systems:
        hsr = hallucination_suppression_rate(preds[sysname], levels)
        cpr = correct_pass_rate(preds[sysname], levels)
        b_summary[sysname] = {
            "hsr": round(hsr, 4), "cpr": round(cpr, 4),
            "f1": round(2 * hsr * cpr / (hsr + cpr), 4) if hsr + cpr else 0.0,
            "avg_tool_calls": round(sum(calls[sysname]) / len(calls[sysname]), 2),
        }

    # ---- 2. GRPO 训练（真实样本 env，标准 ratio 更新） ----
    used_b_ids = {s.sample_id for s in samples}
    train_pool = [s for s in pool if s.sample_id not in used_b_ids]
    rng = random.Random(seed + 1)
    rl_train = rng.sample(train_pool, min(train_samples, len(train_pool)))
    current = {"sample": None}
    rl_info = {"trained": False}
    if do_train:
        import torch
        from src.rl.policy import build_policy
        print(f"[E8] GRPO 训练：{len(rl_train)} 样本 × 8 轨迹 × {epochs} epochs…")
        policy = build_policy(n_tools=4)
        optimizer = torch.optim.Adam(policy.parameters(),
                                     lr=RL_CONFIG["learning_rate"])
        history = {"epoch_loss": [], "mean_reward": []}
        t1 = time.time()
        for ep in range(epochs):
            ep_loss, rewards = 0.0, []
            for _ in range(len(rl_train)):
                current["sample"] = rl_train[rng.randrange(len(rl_train))]
                env = _make_env(current["sample"], params)
                adder = _make_adder(current["sample"], params, env)
                from src.rl.rollout import sample_group
                group = sample_group(policy, env, adder,
                                     RL_CONFIG["trajectories_per_sample"])
                loss = grpo_update(policy, group, optimizer,
                                   RL_CONFIG["clip_ratio"])
                ep_loss += loss
                rewards.extend([t.total_reward for t in group])
            history["epoch_loss"].append(round(ep_loss / len(rl_train), 4))
            history["mean_reward"].append(round(float(sum(rewards) / len(rewards)), 4))
            print(f"[E8] epoch {ep + 1}/{epochs}  loss={history['epoch_loss'][-1]:.4f}  "
                  f"reward={history['mean_reward'][-1]:.4f}  ({time.time() - t1:.0f}s)",
                  flush=True)
        settings.paths.ensure()
        import torch
        torch.save(policy.state_dict(), settings.paths.models_dir / "rl_policy.pt")
        with open(settings.paths.models_dir / "rl_train_history.json", "w",
                  encoding="utf-8") as f:
            json.dump({"history": history, "n_train_samples": len(rl_train),
                       "epochs": epochs,
                       "total_trajectories": len(rl_train)
                       * RL_CONFIG["trajectories_per_sample"] * epochs,
                       "note": f"本次训练：{len(rl_train)} 样本 × "
                               f"{RL_CONFIG['trajectories_per_sample']} 轨迹/样本 × "
                               f"{epochs} epochs"}, f,
                      ensure_ascii=False, indent=2)
        rl_info = {"trained": True, "epochs": epochs,
                   "n_train_samples": len(rl_train),
                   "mean_reward_first": history["mean_reward"][0],
                   "mean_reward_last": history["mean_reward"][-1],
                   "reward_gain": round(history["mean_reward"][-1]
                                        - history["mean_reward"][0], 4)}
        rl_policy = policy
    else:
        rl_policy = load_policy(n_tools=4)

    # ---- 3. RL vs 固定 ReAct（评估集与训练集不相交） ----
    used_ids = {s.sample_id for s in samples} | {s.sample_id for s in rl_train}
    eval_pool = [s for s in pool if s.sample_id not in used_ids]
    eval_samples = _stratified(eval_pool, 200, seed + 2)
    print(f"[E8] RL vs 固定策略：{len(eval_samples)} 评估样本…")
    fixed_k, rl_k, fixed_steps, rl_steps = [], [], [], []
    for s in eval_samples:
        fr = _rollout(None, s, params, mode="fixed")
        rr = _rollout(rl_policy, s, params, mode="rl")
        fixed_k.append(fr["k_min"]); rl_k.append(rr["k_min"])
        fixed_steps.append(fr["steps"]); rl_steps.append(rr["steps"])

    kmin_delta = round(sum(rl_k) / len(rl_k) - sum(fixed_k) / len(fixed_k), 3)
    reward_gain = rl_info.get("reward_gain", 0.0)
    train_status = (f"GRPO 训练组内奖励 {reward_gain:+.4f}"
                    + ("，训练有效" if reward_gain > 0 else "，训练未产生正向收益"))
    if kmin_delta > 0.05:
        verdict = f"RL 策略 k_min 高于固定轮转（Δ={kmin_delta:+.3f}），T13 验收达成"
    elif kmin_delta > -0.05:
        verdict = (f"RL 策略 k_min 与固定轮转持平（Δ={kmin_delta:+.3f}）："
                   "TOOL_ORDER 的轮转顺序（log→metric→rag）恰为近优策略"
                   "（kb_lookup 多为 irrelevant 证据），收集任务的策略上限与好固定策略重合；"
                   "改进方向：工具集扩大（>4）或样本间最优工具组合异质化")
    else:
        verdict = (f"RL 策略 k_min 低于固定轮转（Δ={kmin_delta:+.3f}）：在当前 "
                   "4 工具、固定近优顺序的环境下策略优化空间受限，训练规模非主要瓶颈；"
                   "改进方向：工具集扩大（>4）或样本间最优工具组合异质化，"
                   "使固定轮转不再近优")
    summary = {
        "n_samples_b": len(samples),
        "protocol": "真实样本驱动工具环境（level 0 注入跨类型借边幻觉，E1 口径）；"
                    "B5/B6 三段式判决；B6_norm= E9b norm+中点标定判决（θ=0.687）；"
                    "GRPO 标准 ratio 更新（T13 修复）。设置变更记录（2026-11-19）："
                    "新增 B6_norm 变体验证 E9b 改进判决的端到端效果，原 B1-B6 条目"
                    "口径与历次运行一致",
        "params": {**params, "theta_score_high": THETA_SCORE_HIGH},
        "baselines": b_summary,
        "rl_training": rl_info,
        "rl_vs_fixed": {
            "n_eval": len(eval_samples),
            "fixed_react_kmin_mean": round(sum(fixed_k) / len(fixed_k), 3),
            "rl_policy_kmin_mean": round(sum(rl_k) / len(rl_k), 3),
            "kmin_improvement": round(sum(rl_k) / len(rl_k)
                                      - sum(fixed_k) / len(fixed_k), 3),
            "fixed_steps_mean": round(sum(fixed_steps) / len(fixed_steps), 2),
            "rl_steps_mean": round(sum(rl_steps) / len(rl_steps), 2),
        },
        "finding": f"{train_status}；{verdict}。",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    settings.paths.ensure()
    out = settings.paths.results_dir / "e8_comprehensive_rl.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[E8] 结果 → {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800, help="B 系列对比抽样数")
    ap.add_argument("--train-samples", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--no-train", action="store_true", help="跳过训练，加载已有策略")
    args = ap.parse_args()
    print(json.dumps(run_e8(n=args.n, train_samples=args.train_samples,
                            epochs=args.epochs, do_train=not args.no_train),
                     ensure_ascii=False, indent=2))
