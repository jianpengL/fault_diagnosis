"""方案 B' 验证：多语种嵌入模型下，FA 借边 vs 真 supports 是否语义可分。

背景：all-MiniLM-L6-v2 是英文模型，面对中文根因描述与中英混排日志，
cos 全部塌在 0 附近（AUC=0.528，等于随机）。本脚本换
paraphrase-multilingual-MiniLM-L12-v2（中英对齐）重算同一批边的
cos(evidence, root_cause)，看 AUC 是否越过 0.70 的可实施线。

只看语义通道的判别力，不涉及模型训练——AUC 高则"加 cross 语义特征
+ 重训"值得投入，否则语义路线到此为止。
"""
import os
import sys

sys.path.insert(0, ".")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("HF_HUB_OFFLINE", None)

import numpy as np
import torch

from config.settings import settings

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
N_SAMPLE = 600          # 每组最多采样多少条（控编码耗时）

samples = torch.load(settings.paths.gnn_training_dir / "test.pt",
                     weights_only=False)["samples"]

fa_txt, sup_txt, irr_txt = [], [], []
root_cache: dict[str, str] = {}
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
        if eid.startswith("fa_"):
            fa_txt.append((ev.content, root))
        elif y == 1:
            continue
        elif rel == "supports":
            sup_txt.append((ev.content, root))
        elif rel == "irrelevant":
            irr_txt.append((ev.content, root))

rng = np.random.default_rng(42)
if len(sup_txt) > N_SAMPLE:
    sup_txt = [sup_txt[i] for i in rng.choice(len(sup_txt), N_SAMPLE, replace=False)]
if len(irr_txt) > N_SAMPLE:
    irr_txt = [irr_txt[i] for i in rng.choice(len(irr_txt), N_SAMPLE, replace=False)]

print(f"[数据] fa={len(fa_txt)} supports={len(sup_txt)} irrelevant={len(irr_txt)}")
print(f"[加载] {MODEL}（首次需下载 ~470MB）...", flush=True)
# ST 6.x + transformers 5.x 的 AutoProcessor 兼容 bug（Unrecognized
# processing class）同样影响该模型，直接用 transformers 加载 + mean pooling
from transformers import AutoModel, AutoTokenizer
_tok = AutoTokenizer.from_pretrained(MODEL)
_net = AutoModel.from_pretrained(MODEL)
_net.eval()
print("[加载] 完成", flush=True)


def encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            enc = _tok(batch, padding=True, truncation=True,
                       max_length=128, return_tensors="pt")
            hidden = _net(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.numpy())
    return np.vstack(out)


def cos_dist(pairs: list[tuple[str, str]]) -> np.ndarray:
    if not pairs:
        return np.array([])
    ev = encode([p[0] for p in pairs])
    rt = encode([p[1] for p in pairs])
    return (ev * rt).sum(axis=1)


fa_c = cos_dist(fa_txt)
sup_c = cos_dist(sup_txt)
irr_c = cos_dist(irr_txt)

print(f"\n{'组':<18}{'n':>6}{'mean':>8}{'p10':>8}{'p50':>8}{'p90':>8}")
for name, arr in (("fa", fa_c), ("true_supports", sup_c), ("true_irrelevant", irr_c)):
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


if len(fa_c) and len(sup_c):
    # 方向用 1-cos（越不对口越可疑）
    a = auc(-fa_c, -sup_c)
    print(f"\nAUC(FA vs 真 supports) = {a:.3f}   "
          f"[>0.70 可实施 / 0.60-0.70 勉强 / <0.60 无望]")
    # 同时验证语义通道本身是否有效：supports 应显著高于 irrelevant
    if len(irr_c):
        a2 = auc(sup_c, irr_c)
        print(f"AUC(真 supports vs 真 irrelevant) = {a2:.3f}   "
              f"[>0.70 说明语义通道恢复正常]")
    for thr in (0.20, 0.25, 0.30, 0.35, 0.40):
        print(f"  cos<{thr:.2f}: FA 检出 {(fa_c < thr).mean():.1%} / "
              f"真 supports 误伤 {(sup_c < thr).mean():.1%}")
