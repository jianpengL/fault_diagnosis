"""GNN 训练脚本（约 4800 条边，5 折交叉验证）。

对应开题报告 §3.1.4。全图训练（图小），Focal + 对比损失，早停。
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from config.settings import settings
from config.thresholds import GNN_CONFIG
from src.gnn.dataset import GNNDataset, GraphSample, collate_graphs, count_edges
from src.gnn.model import build_gnn, combined_loss

try:
    from sklearn.model_selection import KFold
    _HAS_SK = True
except Exception:
    _HAS_SK = False


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_fold(train_samples: list[GraphSample],
                   val_samples: list[GraphSample],
                   epochs: int = GNN_CONFIG["epochs"],
                   patience: int = GNN_CONFIG["early_stopping_patience"],
                   device: Optional[torch.device] = None,
                   seed: int = 42,
                   drop_cols: Optional[list[int]] = None) -> tuple[torch.nn.Module, dict]:
    """训练单个 fold，返回模型与历史。

    seed 固定 torch 初始化与 dropout：fold 间方差的已知来源是初始化
    敏感性（同一折不同初始化可从 F1=0.9 到崩 0——诊断脚本复现验证），
    固定后每折从良好起点出发，训练完全可复现。
    """
    device = device or _device()
    torch.manual_seed(seed)
    model = build_gnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=GNN_CONFIG["lr"],
                                  weight_decay=GNN_CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=GNN_CONFIG["lr"] * 0.05)
    train_ds = GNNDataset(train_samples, drop_cols=drop_cols)
    val_ds = GNNDataset(val_samples, drop_cols=drop_cols)

    best_val_f1 = -1.0
    best_state = None
    history = {"train_loss": [], "val_f1": []}
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for i in range(len(train_ds)):
            batch = train_ds[i]
            x = batch["x"].to(device)
            ei = batch["edge_index"].to(device)
            ea = batch["edge_attr"].to(device)
            y = batch["edge_labels"].to(device)
            if ei.shape[1] == 0:
                continue
            optimizer.zero_grad()
            probs = model(x, ei, ea)
            # 取节点嵌入用于对比损失（用 encode）
            node_emb = model.encode(x, ei)
            loss = combined_loss(probs, node_emb, ei, y,
                                 alpha_contrast=GNN_CONFIG["alpha_contrast"],
                                 focal_alpha=GNN_CONFIG.get("focal_alpha", 0.25))
            if not torch.isfinite(loss):
                # NaN/Inf 防线一：loss 非 finite 的 batch 直接跳过
                optimizer.zero_grad()
                continue
            loss.backward()
            # NaN/Inf 防线二（关键）：loss finite 但 backward 产生 NaN 梯度时，
            # clip_grad_norm_ 会把整个参数乘成 NaN（norm=nan→scale=nan），
            # 必须在梯度级拦截，否则一个毒 batch 毁掉整折训练
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                optimizer.zero_grad()
                continue
            # 梯度裁剪：对比损失的 sqrt 奇点已 clamp，此处作第三道兜底
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach())
        scheduler.step()
        avg_loss = total_loss / max(len(train_ds), 1)

        val_f1 = evaluate_f1(model, val_ds, device)
        history["train_loss"].append(avg_loss)
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def evaluate_f1(model, ds: GNNDataset, device: torch.device,
                theta: float = GNN_CONFIG["theta_gnn"]) -> float:
    """评估边错误检测 F1。"""
    tp = fp = fn = 0
    model.eval()
    for i in range(len(ds)):
        batch = ds[i]
        x = batch["x"].to(device)
        ei = batch["edge_index"].to(device)
        ea = batch["edge_attr"].to(device)
        y = batch["edge_labels"].cpu().numpy()
        if ei.shape[1] == 0:
            continue
        probs = model(x, ei, ea).cpu().numpy()
        pred = (probs > theta).astype(int)
        tp += int(((pred == 1) & (y == 1)).sum())
        fp += int(((pred == 1) & (y == 0)).sum())
        fn += int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


@torch.no_grad()
def evaluate_pr(model, ds: GNNDataset, device: torch.device,
                theta: float = GNN_CONFIG["theta_gnn"]) -> dict:
    """评估边错误检测的 Precision / Recall / F1 与混淆计数。"""
    tp = fp = fn = 0
    model.eval()
    for i in range(len(ds)):
        batch = ds[i]
        x = batch["x"].to(device)
        ei = batch["edge_index"].to(device)
        ea = batch["edge_attr"].to(device)
        y = batch["edge_labels"].cpu().numpy()
        if ei.shape[1] == 0:
            continue
        probs = model(x, ei, ea).cpu().numpy()
        pred = (probs > theta).astype(int)
        tp += int(((pred == 1) & (y == 1)).sum())
        fp += int(((pred == 1) & (y == 0)).sum())
        fn += int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


@torch.no_grad()
def evaluate_f1(model, ds: GNNDataset, device: torch.device,
                theta: float = GNN_CONFIG["theta_gnn"]) -> float:
    """评估边错误检测 F1（evaluate_pr 的简化版）。"""
    return evaluate_pr(model, ds, device, theta)["f1"]


def _group_kfold_indices(group_ids: list[str], k_folds: int,
                         seed: int) -> list[list[int]]:
    """按组（源样本）划分 k 折：同组样本不跨折，防注入变体泄漏。"""
    rng = random.Random(seed)
    uniq = sorted(set(group_ids))
    rng.shuffle(uniq)
    folds: list[list[str]] = [[] for _ in range(k_folds)]
    for i, g in enumerate(uniq):
        folds[i % k_folds].append(g)
    group_to_fold = {g: i for i, fs in enumerate(folds) for g in fs}
    out: list[list[int]] = [[] for _ in range(k_folds)]
    for idx, g in enumerate(group_ids):
        out[group_to_fold[g]].append(idx)
    return out


def train_with_cv(samples: list[GraphSample],
                  k_folds: int = GNN_CONFIG["cv_folds"],
                  save: bool = True,
                  seed: int = 42,
                  group_ids: Optional[list[str]] = None) -> dict:
    """K 折交叉验证训练，返回平均指标并保存最佳模型。

    ``group_ids`` 提供时按源样本分组划分（推荐：注入变体同源不跨折），
    否则退化为逐样本随机划分。
    """
    n = len(samples)
    if n < k_folds:
        k_folds = n

    if group_ids is not None and len(group_ids) == n:
        fold_indices = _group_kfold_indices(group_ids, k_folds, seed)
    else:
        order = list(range(n))
        random.Random(seed).shuffle(order)
        fold_size = n // k_folds if k_folds else n
        fold_indices = [order[i * fold_size:(i + 1) * fold_size]
                        for i in range(k_folds)]

    results = []
    best_model = None
    best_f1 = -1.0

    for fold, val_idx in enumerate(fold_indices):
        val_idx_set = set(val_idx)
        train = [s for i, s in enumerate(samples) if i not in val_idx_set]
        val = [samples[i] for i in val_idx]
        model, hist = train_one_fold(train, val)
        # 取早停加载的 best epoch 指标（hist[-1] 是最后一次评估，可能已过峰）
        f1 = max(hist["val_f1"]) if hist["val_f1"] else 0.0
        results.append({"fold": fold, "val_f1": f1,
                        "n_train": count_edges(train),
                        "n_val": count_edges(val),
                        "history": hist})
        print(f"  fold {fold}: best_val_f1={f1:.4f} "
              f"(train {count_edges(train)} 边 / val {count_edges(val)} 边)")
        if f1 > best_f1:
            best_f1 = f1
            best_model = model

    avg_f1 = float(np.mean([r["val_f1"] for r in results])) if results else 0.0
    summary = {
        "n_edges_total": count_edges(samples),
        "folds": k_folds,
        "grouped": group_ids is not None,
        "per_fold_f1": [r["val_f1"] for r in results],
        "mean_val_f1": avg_f1,
    }

    if save and best_model is not None:
        settings.paths.ensure()
        path = settings.paths.models_dir / "gnn_best.pt"
        torch.save(best_model.state_dict(), path)
        with open(settings.paths.models_dir / "gnn_train_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        summary["model_path"] = str(path)

    return summary


def load_trained_gnn(path: Optional[Path] = None) -> torch.nn.Module:
    """加载训练好的 GNN 模型。"""
    device = _device()
    model = build_gnn().to(device)
    if path is None:
        path = settings.paths.models_dir / "gnn_best.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
