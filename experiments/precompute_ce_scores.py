"""预计算 cross-encoder 语义分数缓存（T4 训练前运行一次）。

T4 的节点特征包含 1 维 CE 分数（证据 ↔ 根因）。训练/评估期间逐边
惰性推理会让首个 epoch 慢 25 分钟，故先遍历全部划分的唯一
(content, root) 对批量预热，之后全程命中缓存（O(1)）。

用法：
    python -m experiments.precompute_ce_scores
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

import torch

from config.settings import settings
from src.gnn.semantic import CE_MODEL_NAME, cache_size, score_pairs


def main() -> None:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for split in ("train", "val", "test"):
        path = settings.paths.gnn_training_dir / f"{split}.pt"
        if not path.exists():
            print(f"[预热] 跳过缺失划分: {split}")
            continue
        samples = torch.load(path, weights_only=False)["samples"]
        for s in samples:
            root = s.graph.root_cause or ""
            if not root:
                continue
            for u, d in s.graph.graph.nodes(data=True):
                if d.get("kind") != "evidence":
                    continue
                content = d["data"].content or ""
                key = (content, root)
                if content and key not in seen:
                    seen.add(key)
                    pairs.append(key)

    print(f"[预热] 唯一 (content, root) 对: {len(pairs)}；"
          f"缓存已有 {cache_size()} 条；模型 {CE_MODEL_NAME}")
    t0 = time.time()
    score_pairs(pairs, verbose=True)
    print(f"[预热] 完成，耗时 {time.time() - t0:.0f}s，缓存 {cache_size()} 条")


if __name__ == "__main__":
    main()
