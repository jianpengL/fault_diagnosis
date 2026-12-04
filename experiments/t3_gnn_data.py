"""T3: GNN 训练数据构造（真值层 L1 + 注入层 L2，输出到 data/gnn_training/）。

数据分层：
  L1 真值层   53 个精标样本（200 条人工真值边）：人工 relation 覆盖预标，
              预标 ≠ 人工 的边 is_error=1（真实错误边）。不注入额外误差。
  L2 注入层   样本池其余样本，每张图生成 n_variants 个注入副本，
              每副本注入 15% FP + 15% FN（INJECTION_CONFIG）。
              与真值库重叠的边先用人工 relation 修正再注入。
  L3 弱标注层 依赖 LLM 多次采样取众数；当前环境 LLM 不可用时跳过。

划分：按源样本分层随机切分 train/val/test = 70/15/15（seed 固定），
同一样本的所有图（含注入变体）只出现在一个集合，避免泄漏。

用法：
    python -m experiments.t3_gnn_data                # 默认 3 变体
    python -m experiments.t3_gnn_data --n-variants 2 --seed 42

产出：
    data/gnn_training/{train,val,test}.pt + build_meta.json
验收（TASKS.md T3）：总训练边数 ≥ 17600
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path

import torch

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS, INJECTION_CONFIG
from experiments.data.dataset import (
    _load_from_json, build_evidence_graph_from_sample, load_processed_samples,
)
from experiments.data.injection import build_injected_samples
from src.evidence_graph.models import ROOT_NODE_ID, Relation
from src.gnn.dataset import GraphSample, count_edges

REL_VALUES = ("supports", "contradicts", "irrelevant")


# --------------------------------------------------------------- 真值库

def load_ground_truth() -> tuple[dict[str, str], list[str]]:
    """读精标真值库，返回 (task_id -> 最终标签, 未仲裁的 task_id)。

    最终标签：有仲裁取 arbiter；两人一致取一致值；不一致且未仲裁 → UNRESOLVED。
    """
    path = settings.paths.annotations_dir / "fine_annotations.json"
    if not path.exists():
        raise SystemExit(
            "[T3] 找不到真值库 data/annotations/fine_annotations.json，"
            "请先完成 T2 精标（annotate export-fine / apply / kappa）")
    state = json.loads(path.read_text(encoding="utf-8"))
    gt: dict[str, str] = {}
    unresolved: list[str] = []
    for tid, rec in state.get("records", {}).items():
        labels = rec.get("labels", {})
        if "arbiter" in labels:
            gt[tid] = labels["arbiter"]
        elif len(set(labels.values())) == 1:
            gt[tid] = next(iter(labels.values()))
        else:
            unresolved.append(tid)
    bad = [t for t, v in gt.items() if v not in REL_VALUES]
    if bad:
        raise SystemExit(f"[T3] 真值库存在非法标签: {bad[:5]}")
    return gt, unresolved


def _rel_of(spec) -> str:
    r = spec[3]
    return r.value if hasattr(r, "value") else str(r).lower()


def _prewarm_embeddings(pool) -> None:
    """建图前批量预编码全部唯一文本（含 PCA 重新拟合）。

    逐边调用 embed_one 会退化为 1~5 条的小批量编码，CPU 上极慢；
    预先一次性编码全部唯一文本（root_cause + 证据 content），
    建图时全部命中缓存。
    """
    texts = set()
    for s in pool:
        texts.add(s.root_cause)
        for spec in s.evidence_specs:
            texts.add(spec[2])
    texts.add("routine: INFO health check ok every 30s")
    texts.add("routine health check")
    from src.evidence_graph.embedding import embed_texts
    print(f"[T3] 预编码嵌入: {len(texts)} 个唯一文本（含 PCA 重新拟合）")
    t0 = time.time()
    embed_texts(sorted(texts), fit=True)
    print(f"[T3] 预编码完成: {time.time() - t0:.0f}s")


def _apply_ground_truth(G, sample, gt: dict[str, str]) -> int:
    """用人工真值修正图中的边 relation，返回被修正（=真实错误边）数。"""
    n_err = 0
    for i, spec in enumerate(sample.evidence_specs):
        tid = f"{sample.sample_id}#ev{i}"
        if tid not in gt:
            continue
        eid = f"{sample.sample_id}_ev{i}"
        if not G.graph.has_node(eid) or not G.graph.has_edge(eid, ROOT_NODE_ID):
            continue
        ev = G.graph.nodes[eid]["data"]
        gt_rel = Relation(gt[tid])
        is_err = 0
        if ev.relation != gt_rel:
            is_err = 1          # 预标 ≠ 人工真值：真实存在的错误标注边
        ev.relation = gt_rel
        ev.is_error = is_err
        ev.ground_truth_relation = gt_rel
        G.graph[eid][ROOT_NODE_ID]["relation"] = gt_rel
        n_err += is_err
    return n_err


# --------------------------------------------------------------- L1 / L2

def build_l1_samples(pool, gt: dict[str, str]) -> tuple[list[GraphSample], dict]:
    """真值层：精标样本建图并应用真值，不注入额外误差。"""
    l1_sids = {tid.split("#ev")[0] for tid in gt}
    pool_by_id = {s.sample_id: s for s in pool}
    missing = sorted(l1_sids - set(pool_by_id))
    if missing:
        print(f"[T3][警告] {len(missing)} 个真值样本不在样本池中: {missing[:3]}")

    samples: list[GraphSample] = []
    stats = {"samples": 0, "edges": 0, "corrected": 0}
    for sid in sorted(l1_sids & set(pool_by_id)):
        s = pool_by_id[sid]
        G = build_evidence_graph_from_sample(s, DEFAULT_PARAMS)
        stats["corrected"] += _apply_ground_truth(G, s, gt)
        edges = list(G.graph.edges(data=True))
        labels = [G.graph.nodes[u]["data"].is_error for u, _, _ in edges]
        samples.append(GraphSample(
            graph=G, edge_labels=labels, edge_ids=[u for u, _, _ in edges],
            sample_id=sid, source="l1_truth",
        ))
        stats["samples"] += 1
        stats["edges"] += len(labels)
    return samples, stats


def build_l2_samples(pool, gt: dict[str, str], n_variants: int,
                     seed: int) -> tuple[list[GraphSample], dict]:
    """注入层：池中非精标样本 × n_variants 个注入副本。"""
    l1_sids = {tid.split("#ev")[0] for tid in gt}
    rest = [s for s in pool if s.sample_id not in l1_sids]
    clean_graphs = [build_evidence_graph_from_sample(s, DEFAULT_PARAMS)
                    for s in rest]
    variants = build_injected_samples(
        clean_graphs,
        fp_rate=INJECTION_CONFIG["fp_rate"],
        fn_rate=INJECTION_CONFIG["fn_rate"],
        seed=seed, n_variants=n_variants,
        fa_rate=INJECTION_CONFIG.get("fa_rate", 0.0),
        camouflage_rate=INJECTION_CONFIG.get("camouflage_rate", 0.85),
        # FA 硬负例只借同数据集其他图的边（跨 fault_type）：模拟"同一系统
        # 日志库内的检索污染"，与 E1 幻觉注入同构造，训练 GNN 识别该形态
        donor_groups=[s.dataset for s in rest],
    )
    # GraphSample 补充源样本 id：注入顺序为 v0 全部图、v1 全部图、...
    n_graphs = len(rest)
    for i, v in enumerate(variants):
        v.sample_id = rest[i % n_graphs].sample_id

    n_err = sum(sum(v.edge_labels) for v in variants)
    stats = {
        "samples": len(rest), "graphs": len(variants),
        "edges": count_edges(variants), "injected_errors": n_err,
        "fp_rate_actual": round(n_err / max(1, count_edges(variants)), 4),
    }
    return variants, stats


# --------------------------------------------------------------- 划分与保存

def stratified_split(groups: dict[str, list[GraphSample]],
                     meta_of: dict[str, dict],
                     seed: int = 42,
                     ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                     ) -> tuple[list[GraphSample], list[GraphSample], list[GraphSample]]:
    """按 (dataset, fault_type) 分层，以源样本为单位切分 70/15/15。"""
    rng = random.Random(seed)
    by_key: dict[tuple, list[str]] = collections.defaultdict(list)
    for sid in groups:
        m = meta_of[sid]
        by_key[(m["dataset"], m["fault_type"])].append(sid)

    splits: list[list[str]] = [[], [], []]
    for key in sorted(by_key):
        sids = sorted(by_key[key])
        rng.shuffle(sids)
        n = len(sids)
        n_train = max(1, round(n * ratios[0])) if n >= 2 else 1
        n_val = round(n * ratios[1]) if n >= 3 else (1 if n == 3 else 0)
        n_train = min(n_train, n - n_val) if n > 1 else n
        splits[0].extend(sids[:n_train])
        splits[1].extend(sids[n_train:n_train + n_val])
        splits[2].extend(sids[n_train + n_val:])

    out = []
    for sids in splits:
        out.append([g for sid in sids for g in groups[sid]])
    return tuple(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="experiments.t3_gnn_data", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-variants", type=int, default=3,
                        help="L2 每张图的注入变体数（数据增广，默认 3）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None,
                        help="输出目录（默认 data/gnn_training）")
    args = parser.parse_args(argv)

    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    if not pool:
        raise SystemExit("[T3] 样本池为空，请先运行 experiments.data.preprocess")
    gt, unresolved = load_ground_truth()
    if unresolved:
        print(f"[T3][警告] {len(unresolved)} 条双人不一致且未仲裁，已按预标处理")

    # 建图前批量预编码嵌入（含 PCA 重新拟合，覆盖旧投影矩阵）
    _prewarm_embeddings(pool)

    # L1 真值层
    l1, l1_stats = build_l1_samples(pool, gt)
    print(f"[T3] L1 真值层: {l1_stats['samples']} 个样本 / {l1_stats['edges']} 条边 / "
          f"真实错误边 {l1_stats['corrected']}")

    # L2 注入层
    l2, l2_stats = build_l2_samples(pool, gt, args.n_variants, args.seed)
    print(f"[T3] L2 注入层: {l2_stats['samples']} 个样本 × {args.n_variants} 变体 "
          f"= {l2_stats['graphs']} 张图 / {l2_stats['edges']} 条边 / "
          f"注入错误边 {l2_stats['injected_errors']} ({l2_stats['fp_rate_actual']:.1%})")

    # L3 弱标注层：依赖 LLM 多次采样，当前未启用
    print("[T3] L3 弱标注层: 跳过（依赖 LLM 多次采样取众数，当前环境未启用）")

    # 分层划分（按源样本分组，防泄漏）
    pool_by_id = {s.sample_id: s for s in pool}
    meta_of = {sid: {"dataset": pool_by_id[sid].dataset,
                     "fault_type": pool_by_id[sid].fault_type}
               for sid in {g.sample_id for g in l1 + l2}}
    groups: dict[str, list[GraphSample]] = collections.defaultdict(list)
    for g in l1 + l2:
        groups[g.sample_id].append(g)
    train, val, test = stratified_split(groups, meta_of, seed=args.seed)

    total_edges = count_edges(train) + count_edges(val) + count_edges(test)
    print(f"[T3] 划分(按源样本): train {count_edges(train)} 边 / "
          f"val {count_edges(val)} 边 / test {count_edges(test)} 边，"
          f"合计 {total_edges}")

    # 错误边占比
    for name, part in (("train", train), ("val", val), ("test", test)):
        n_err = sum(sum(s.edge_labels) for s in part)
        n = max(1, count_edges(part))
        print(f"     {name}: 错误边 {n_err} ({n_err / n:.1%})")

    # 保存
    out_dir = Path(args.out_dir) if args.out_dir else settings.paths.gnn_training_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed, "n_variants": args.n_variants,
        "fp_rate": INJECTION_CONFIG["fp_rate"],
        "fn_rate": INJECTION_CONFIG["fn_rate"],
        "pool_size": len(pool), "ground_truth_edges": len(gt),
        "l1": l1_stats, "l2": l2_stats, "l3": "skipped (llm unavailable)",
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "total_edges": total_edges,
    }
    for name, part in (("train", train), ("val", val), ("test", test)):
        torch.save({"samples": part, "meta": meta}, out_dir / f"{name}.pt")
    (out_dir / "build_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[T3] 产出 → {out_dir}\\{{train,val,test}}.pt + build_meta.json")

    target = 17600
    status = "✓ 达标" if total_edges >= target else "✗ 未达标（可提高 --n-variants）"
    print(f"[T3] 验收: 总边数 {total_edges} ≥ {target} {status}")


if __name__ == "__main__":
    main()
