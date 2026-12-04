"""方案 B'' 最终验证：cross-encoder 能否判别"证据是否支持该根因"。

bi-encoder（MiniLM / 多语种 MiniLM）把证据与根因分别编码再算余弦，
无法建模"原始日志行"与"人工中文摘要"之间的表达层鸿沟（实测 AUC 0.607）。
cross-encoder 对 (证据, 根因) 联合编码，具备配对判断能力。

若 AUC > 0.75：可把 CE 分数作为 VRC 的独立证据真伪信号（或节点特征），
I2 的"语义真伪检测"叙事成立；若仍 <0.65：语义路线到此为止，走方案 A。
"""
import os
import sys

sys.path.insert(0, ".")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("HF_HUB_OFFLINE", None)

import numpy as np
import torch

from config.settings import settings

MODEL = "BAAI/bge-reranker-base"
N_SAMPLE = 600

samples = torch.load(settings.paths.gnn_training_dir / "test.pt",
                     weights_only=False)["samples"]

fa_pairs, sup_pairs, irr_pairs = [], [], []
for s in samples:
    if not s.source.startswith("l2_injected"):
        continue
    root = s.graph.root_cause or ""
    if not root:
        continue
    node_by_eid = {u: d for u, d in s.graph.graph.nodes(data=True)
                   if d.get("kind") == "evidence"}
    for eid, y in zip(s.edge_ids, s.edge_labels):
        d = node_by_eid.get(eid)
        if d is None:
            continue
        ev = d["data"]
        rel = getattr(ev.relation, "value", ev.relation)
        pair = (ev.content, root)
        if eid.startswith("fa_"):
            fa_pairs.append(pair)
        elif y == 1:
            continue
        elif rel == "supports":
            sup_pairs.append(pair)
        elif rel == "irrelevant":
            irr_pairs.append(pair)

rng = np.random.default_rng(42)
if len(sup_pairs) > N_SAMPLE:
    sup_pairs = [sup_pairs[i] for i in rng.choice(len(sup_pairs), N_SAMPLE, replace=False)]
if len(irr_pairs) > N_SAMPLE:
    irr_pairs = [irr_pairs[i] for i in rng.choice(len(irr_pairs), N_SAMPLE, replace=False)]

print(f"[数据] fa={len(fa_pairs)} supports={len(sup_pairs)} irrelevant={len(irr_pairs)}")
print(f"[加载] {MODEL} ...", flush=True)
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
net = AutoModelForSequenceClassification.from_pretrained(MODEL)
net.eval()
print("[加载] 完成", flush=True)


def score(pairs: list[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            b = pairs[i:i + batch_size]
            enc = tok([p[0] for p in b], [p[1] for p in b], padding=True,
                      truncation=True, max_length=256, return_tensors="pt")
            logits = net(**enc).logits.view(-1)
            out.append(torch.sigmoid(logits).numpy())
    return np.concatenate(out) if out else np.array([])


fa_s = score(fa_pairs)
sup_s = score(sup_pairs)
irr_s = score(irr_pairs)

print(f"\n{'组':<18}{'n':>6}{'mean':>8}{'p10':>8}{'p50':>8}{'p90':>8}")
for name, arr in (("fa", fa_s), ("true_supports", sup_s), ("true_irrelevant", irr_s)):
    if len(arr):
        print(f"{name:<18}{len(arr):>6}{arr.mean():>8.3f}"
              f"{np.percentile(arr, 10):>8.3f}{np.percentile(arr, 50):>8.3f}"
              f"{np.percentile(arr, 90):>8.3f}")


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels == 1].sum()
                  - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


if len(fa_s) and len(sup_s):
    print(f"\nAUC(FA vs 真 supports) = {auc(fa_s, sup_s):.3f}  "
          f"[>0.75 可实施 / 0.65-0.75 勉强 / <0.65 无望]")
    if len(irr_s):
        print(f"AUC(真 supports vs 真 irrelevant) = {auc(sup_s, irr_s):.3f}  "
              f"[>0.75 说明语义通道真正打通]")
    print("\n若以下阈值作为'疑似语义不对口'判定：")
    for thr in (0.3, 0.4, 0.5, 0.6):
        print(f"  score<{thr:.1f}: FA 检出 {(fa_s < thr).mean():.1%} / "
              f"真 supports 误伤 {(sup_s < thr).mean():.1%}")
