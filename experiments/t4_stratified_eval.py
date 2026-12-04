"""T4 分层评估：按边来源分组报告 GNN 检测能力。

动机（论文口径）：整体 test F1=0.945 是"同分布注入"口径，需回答
"这个数字里有多少靠注入易分边撑起来"。本脚本把 test 边按来源拆分：

  l1_real_error   L1 人工精标注的真实错误边（最接近真实 LLM 错误）
  l1_normal       L1 人工精标注的正常边
  l2_fp           注入假阳性（irrelevant → supports）
  l2_fn           注入假阴性（supports → irrelevant）
  l2_fa           FA 硬负例（借同数据集其他图的真 supports 边）
  l2_normal       注入层未改动的正常边

FA 边经 evidence id 前缀 "fa_" 识别（injection.py 构造），FP/FN 经
错误边的 relation 区分（FP→SUPPORTS，FN→IRRELEVANT）。

用法：
    python -m experiments.t4_stratified_eval            # 默认 theta=0.50
    python -m experiments.t4_stratified_eval --theta 0.6
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

sys.path.insert(0, ".")

import numpy as np
import torch

from config.settings import settings
from config.thresholds import GNN_CONFIG
from src.gnn.dataset import GNNDataset, count_edges
from src.gnn.train import load_trained_gnn

GROUPS = ("l1_real_error", "l1_normal", "l2_fp", "l2_fn", "l2_fa", "l2_normal")


def edge_group(sample, eid: str, label: int) -> str:
    """按来源给单条边归类。"""
    if sample.source == "l1_truth":
        return "l1_real_error" if label else "l1_normal"
    if eid.startswith("fa_"):
        return "l2_fa"
    if label:
        node = sample.graph.graph.nodes[eid]["data"]
        rel = getattr(node.relation, "value", node.relation)
        return "l2_fp" if rel == "supports" else "l2_fn"
    return "l2_normal"


def run(theta: float | None = None) -> dict:
    theta = float(GNN_CONFIG["theta_gnn"]) if theta is None else theta
    samples = torch.load(settings.paths.gnn_training_dir / "test.pt",
                         weights_only=False)["samples"]
    model = load_trained_gnn()
    device = next(model.parameters()).device
    ds = GNNDataset(samples)

    # 组统计：n / 概率和 / 命中数
    stat = {g: {"n": 0, "p_sum": 0.0, "hit": 0} for g in GROUPS}
    # 全局混淆矩阵的混淆边归因
    fp_by_group: dict[str, int] = defaultdict(int)
    fn_by_group: dict[str, int] = defaultdict(int)

    with torch.no_grad():
        for i in range(len(ds)):
            batch = ds[i]
            x, ei, ea = (batch["x"].to(device), batch["edge_index"].to(device),
                         batch["edge_attr"].to(device))
            if ei.shape[1] == 0:
                continue
            probs = model(x, ei, ea).cpu().numpy()
            labels = batch["edge_labels"].numpy().astype(int)
            s = samples[i]
            for eid, y, p in zip(s.edge_ids, labels, probs):
                g = edge_group(s, eid, int(y))
                stat[g]["n"] += 1
                stat[g]["p_sum"] += float(p)
                pred = int(p > theta)
                stat[g]["hit"] += int(pred == int(y))
                if y == 0 and pred == 1:
                    fp_by_group[g] += 1
                if y == 1 and pred == 0:
                    fn_by_group[g] += 1

    table = {}
    for g in GROUPS:
        d = stat[g]
        n = d["n"]
        table[g] = {
            "edges": n,
            "mean_prob": round(d["p_sum"] / n, 4) if n else 0.0,
            "correct_rate": round(d["hit"] / n, 4) if n else 0.0,
        }
    out = {
        "theta": theta,
        "test_edges": count_edges(samples),
        "groups": table,
        "fp_attribution": dict(fp_by_group),
        "fn_attribution": dict(fn_by_group),
    }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="experiments.t4_stratified_eval")
    ap.add_argument("--theta", type=float, default=None)
    args = ap.parse_args(argv)
    res = run(args.theta)

    print(f"[分层评估] theta={res['theta']} / test 边 {res['test_edges']}")
    print(f"{'组':<16}{'边数':>7}{'平均概率':>10}{'判定正确率':>12}")
    for g, d in res["groups"].items():
        print(f"{g:<16}{d['edges']:>7}{d['mean_prob']:>10.4f}"
              f"{d['correct_rate']:>12.4f}")
    print(f"[误报归因] {res['fp_attribution']}")
    print(f"[漏检归因] {res['fn_attribution']}")

    out_path = settings.paths.results_dir / "t4_stratified_eval.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[产出] {out_path}")


if __name__ == "__main__":
    main()
