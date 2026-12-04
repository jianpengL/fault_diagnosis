"""E4：GNN 边质检特征消融（单折，协议与 T4 fold0 完全一致）。

特征布局（128 维，实际使用 88 维，见 src/gnn/features.py）：
  [0:4]    4 因子评分（source/temporal/semantic/specificity）
  [4:68]   证据嵌入（MiniLM PCA 64）
  [68]     LLM 标注置信度
  [69:77]  source/类型 one-hot（各 4 维）
  [77]     时间差
  [78:88]  内容统计（token/关键词/错误词等 10 维）

协议：复现 T4 的 fold0 划分（_group_kfold_indices, seed=42），每组消融
将对应特征列置零后重训（40 epochs，其余超参不变），val 集 P≥R 约束下
扫阈值取 F1。不触碰 gnn_best.pt。

用法：
    python -m experiments.e4_feature_ablation
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, ".")

import torch

from config.settings import settings
from config.thresholds import GNN_CONFIG
from experiments.t4_train_gnn import _load_split
from src.gnn.dataset import GNNDataset, count_edges
from src.gnn.train import (
    _group_kfold_indices, train_one_fold, evaluate_pr,
)

FEATURE_GROUPS: dict[str, list[int]] = {
    "full(对照)": [],
    "-4因子(4)": list(range(0, 4)),
    "-嵌入(64)": list(range(4, 68)),
    "-LLM置信度(1)": [68],
    "-one-hot(8)": list(range(69, 77)),
    "-时间差(1)": [77],
    "-内容统计(10)": list(range(78, 88)),
}


def main() -> None:
    torch.set_num_threads(1)
    epochs = 40          # 与 T4 定稿协议一致（config 默认 100 为 VRC 标定用）
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=str, default=None,
                    help="FEATURE_GROUPS 索引列表（逗号分隔），如 0,1,2；缺省全部")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", type=str, default="e4_feature_ablation.json",
                    help="结果文件名（并行跑多组时各自指定，避免覆盖）")
    args = ap.parse_args()
    epochs = args.epochs
    keys = list(FEATURE_GROUPS.keys())
    if args.groups:
        keys = [keys[int(i)] for i in args.groups.split(",")]

    out_path = settings.paths.results_dir / args.out
    results: dict[str, dict] = {}
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8")).get("results", {})
    train_samples, _ = _load_split("train")
    val_samples, _ = _load_split("val")

    # 复现 T4 fold0 划分（与 train_with_cv 相同逻辑、相同种子）
    folds = _group_kfold_indices([s.sample_id for s in train_samples],
                                 GNN_CONFIG["cv_folds"], 42)
    va_idx = folds[0]
    tr_idx = [i for i in range(len(train_samples)) if i not in set(va_idx)]
    fold_train = [train_samples[i] for i in tr_idx]
    fold_val = [train_samples[i] for i in va_idx]
    print(f"[E4] fold0: train {count_edges(fold_train)} 边 / "
          f"val {count_edges(fold_val)} 边；epochs={epochs}")

    device = None
    for name, cols in FEATURE_GROUPS.items():
        if name not in keys:
            continue
        if name in results:
            print(f"[E4] {name:<14} 已有结果，跳过", flush=True)
            continue
        t0 = time.time()
        model, _ = train_one_fold(fold_train, fold_val,
                                  epochs=epochs, seed=42,
                                  drop_cols=cols or None)
        device = next(model.parameters()).device
        # val 阈值扫描（P≥R 约束，与 T4 协议一致）
        ds = GNNDataset(fold_val, drop_cols=cols or None)
        best = None
        for theta in [round(0.30 + 0.05 * i, 2) for i in range(9)]:
            m = evaluate_pr(model, ds, device, theta=theta)
            if m["precision"] >= m["recall"] and (
                    best is None or m["f1"] >= best[1]["f1"]):
                best = (theta, m)
        if best is None:
            best = (0.50, evaluate_pr(model, ds, device, theta=0.50))
        theta, m = best
        results[name] = {"theta": theta, **{k: round(float(v), 4)
                                            for k, v in m.items()}}
        # 每组完成即落盘（进程中断不丢已完成组，支持断点续跑）
        _save_results(out_path, results)
        print(f"[E4] {name:<14} theta={theta:.2f}  P={m['precision']:.3f} "
              f"R={m['recall']:.3f} F1={m['f1']:.3f}  ({time.time() - t0:.0f}s)",
              flush=True)

    print(f"[E4] 摘要 → {out_path}")


def _save_results(out_path, results: dict) -> None:
    out = {"protocol": "fold0, epochs=40, seed=42, P>=R 阈值约束（与 T4 定稿一致）",
           "feature_groups": FEATURE_GROUPS, "results": results}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
