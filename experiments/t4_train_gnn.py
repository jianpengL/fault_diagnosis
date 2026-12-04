"""T4: GAT 训练驱动（真嵌入数据 + 分组 5 折 CV + 阈值校准 + test 评估）。

流程：
  1. 加载 T3 产物 train/val/test.pt（真嵌入 all-MiniLM-L6-v2 + PCA 64）
  2. train 集上做按源样本分组的 5 折 CV（同源注入变体不跨折），保存最佳折模型
  3. val 集上扫描 theta_gnn：在 Precision ≥ Recall 约束下取 F1 最大者
     （设计取向：宁可漏检不误检）
  4. test 集用该阈值做最终评估
  5. 摘要写 outputs/results/t4_train_summary.json

用法：
    python -m experiments.t4_train_gnn                # GNN_CONFIG 默认超参
    python -m experiments.t4_train_gnn --epochs 60    # 快速验证
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from config.settings import settings
from config.thresholds import GNN_CONFIG
from src.gnn.dataset import GNNDataset, count_edges
from src.gnn.train import load_trained_gnn, train_with_cv, evaluate_pr


def _load_split(name: str):
    path = settings.paths.gnn_training_dir / f"{name}.pt" \
        if hasattr(settings.paths, "gnn_training_dir") \
        else __import__("pathlib").Path(f"data/gnn_training/{name}.pt")
    d = torch.load(path, weights_only=False)
    return d["samples"], d.get("meta", {})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="experiments.t4_train_gnn", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆盖 GNN_CONFIG.epochs")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--alpha-contrast", type=float, default=None)
    args = parser.parse_args(argv)

    if args.epochs:
        GNN_CONFIG["epochs"] = args.epochs
    if args.folds:
        GNN_CONFIG["cv_folds"] = args.folds
    if args.lr:
        GNN_CONFIG["lr"] = args.lr
    if args.alpha_contrast:
        GNN_CONFIG["alpha_contrast"] = args.alpha_contrast
    n_epochs = int(GNN_CONFIG["epochs"])
    n_folds = int(GNN_CONFIG["cv_folds"])
    theta_default = float(GNN_CONFIG["theta_gnn"])

    # 小图训练单线程最快（实测 14 线程反而 2 倍慢）
    torch.set_num_threads(1)

    train_samples, meta = _load_split("train")
    val_samples, _ = _load_split("val")
    test_samples, _ = _load_split("test")
    print(f"[T4] 数据: train {count_edges(train_samples)} 边 / "
          f"val {count_edges(val_samples)} / test {count_edges(test_samples)}"
          f"（seed={meta.get('seed')}, fp={meta.get('fp_rate')}）")
    print(f"[T4] 超参: epochs={GNN_CONFIG['epochs']} lr={GNN_CONFIG['lr']} "
          f"heads={GNN_CONFIG['heads']} alpha_c={GNN_CONFIG['alpha_contrast']}")

    # ---- 1. 分组 5 折 CV（最佳折模型保存为 gnn_best.pt）
    t0 = time.time()
    summary = train_with_cv(
        train_samples, k_folds=n_folds,
        group_ids=[s.sample_id for s in train_samples])
    print(f"[T4] CV 完成: mean_val_f1={summary['mean_val_f1']:.4f} "
          f"({time.time() - t0:.0f}s)")

    # ---- 2. val 集阈值扫描（Precision ≥ Recall 约束）
    import pathlib
    model = load_trained_gnn()
    device = next(model.parameters()).device
    val_ds = GNNDataset(val_samples)
    print("[T4] val 集阈值扫描:")
    best = None
    for theta in [round(0.30 + 0.05 * i, 2) for i in range(9)]:
        m = evaluate_pr(model, val_ds, device, theta=theta)
        ok = m["precision"] >= m["recall"]
        tag = "✓P≥R" if ok else ""
        print(f"  theta={theta:.2f}: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} {tag}")
        if ok and (best is None or m["f1"] >= best[1]["f1"]):
            # >=：F1 并列时取更高 theta（更保守，符合 P≥R 取向）
            best = (theta, m)
    if best is None:
        best = (theta_default, evaluate_pr(
            model, val_ds, device, theta=theta_default))
        print(f"  [警告] 无满足 P≥R 的阈值，回退默认 theta={best[0]}")
    theta_star, val_metrics = best
    print(f"[T4] 选定 theta={theta_star:.2f} "
          f"(val F1={val_metrics['f1']:.3f}, P={val_metrics['precision']:.3f}, "
          f"R={val_metrics['recall']:.3f})")

    # ---- 3. test 集最终评估
    test_ds = GNNDataset(test_samples)
    test_metrics = evaluate_pr(model, test_ds, device, theta=theta_star)
    print(f"[T4] test 最终: P={test_metrics['precision']:.3f} "
          f"R={test_metrics['recall']:.3f} F1={test_metrics['f1']:.3f} "
          f"(tp={test_metrics['tp']} fp={test_metrics['fp']} "
          f"fn={test_metrics['fn']})")

    # ---- 4. 摘要落盘
    out = {
        "data": {"train_edges": count_edges(train_samples),
                 "val_edges": count_edges(val_samples),
                 "test_edges": count_edges(test_samples),
                 "build_meta": meta},
        "config": {k: GNN_CONFIG[k] for k in
                   ("epochs", "lr", "hidden", "heads", "alpha_contrast",
                    "weight_decay", "early_stopping_patience")},
        "cv": {k: summary[k] for k in
               ("folds", "grouped", "per_fold_f1", "mean_val_f1")},
        "theta": theta_star,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "passed": test_metrics["f1"] >= 0.65,
    }
    out_dir = pathlib.Path(settings.paths.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "t4_train_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    status = "✓ 达标" if out["passed"] else "✗ 未达标（需调参）"
    print(f"[T4] 验收: test F1={test_metrics['f1']:.3f} ≥ 0.65 {status}")
    print(f"[T4] 摘要 → {out_dir / 't4_train_summary.json'}")


if __name__ == "__main__":
    main()
