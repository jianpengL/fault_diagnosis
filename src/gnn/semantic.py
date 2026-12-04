"""cross-encoder 语义对齐分数（证据 ↔ 根因）。

背景与依据（实测）：
  bi-encoder 分别编码证据与根因再算余弦，面对"原始日志行 vs 人工中文
  摘要"的表达层鸿沟失效——all-MiniLM-L6-v2 AUC=0.528（英文模型，跨语言
  塌为噪声），多语种 MiniLM AUC=0.607；cross-encoder 对文本对联合编码，
  同一批边 AUC=0.753（FA 借边 vs 真 supports），score<0.4 时检出 75.3%
  的借边、仅"降权"27.3% 的真边。故作为节点特征（而非硬判决）补入。

工程约定：
  - 分数缓存到 data/cache/ce_scores.json，键为 (content, root) 的 sha1；
    训练/评估重复使用直接命中，不再推理（34ms/对，全量约 25 分钟）。
  - 模型不可用（离线/缺文件）时返回中性 0.5，管线不中断。
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
from typing import Iterable

import numpy as np

from config.settings import settings

CE_MODEL_NAME = "BAAI/bge-reranker-base"
NEUTRAL = 0.5          # 分数缺失时的中性值（等价"无从判断"）
_CACHE_PATH = settings.paths.data_dir / "cache" / "ce_scores.json"

_scores: dict[str, float] | None = None
_model = None
_tokenizer = None
_degraded = False
_dirty = 0


def _key(content: str, root: str) -> str:
    h = hashlib.sha1((content + "\x00" + root).encode("utf-8"))
    return h.hexdigest()[:20]


def _load_cache() -> dict[str, float]:
    global _scores
    if _scores is None:
        try:
            _scores = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _scores = {}
    return _scores


def _flush() -> None:
    global _dirty
    if _scores and _dirty:
        try:
            _CACHE_PATH.write_text(
                json.dumps(_scores, ensure_ascii=False), encoding="utf-8")
            _dirty = 0
        except OSError:
            pass


atexit.register(_flush)


def _load_model():
    """懒加载 cross-encoder（transformers 直接加载，绕开 ST 6.x 兼容 bug）。"""
    global _model, _tokenizer, _degraded
    if (_model is not None) or _degraded:
        return _model
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(CE_MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(CE_MODEL_NAME)
        _model.eval()
    except Exception as e:                      # 离线 / 缺文件
        print(f"[semantic] 警告: {CE_MODEL_NAME} 不可用({type(e).__name__})，"
              f"CE 分数退化为中性 {NEUTRAL}")
        _degraded = True
    return _model


def score_pairs(pairs: Iterable[tuple[str, str]], batch_size: int = 64,
                verbose: bool = False) -> dict[str, float]:
    """批量计算并缓存 (content, root) → CE 分数；返回本次涉及的键值。"""
    global _dirty
    cache = _load_cache()
    todo: list[tuple[str, str, str]] = []
    for content, root in pairs:
        if not content or not root:
            continue
        k = _key(content, root)
        if k not in cache:
            todo.append((k, content, root))
    # 去重（同批内重复对只算一次）
    seen: set[str] = set()
    uniq = [t for t in todo if not (t[0] in seen or seen.add(t[0]))]

    if uniq:
        model = _load_model()
        if model is not None:
            import torch
            tok = _tokenizer
            with torch.no_grad():
                for i in range(0, len(uniq), batch_size):
                    b = uniq[i:i + batch_size]
                    enc = tok([t[1] for t in b], [t[2] for t in b],
                              padding=True, truncation=True,
                              max_length=256, return_tensors="pt")
                    logits = model(**enc).logits.view(-1)
                    for (k, _, _), p in zip(b, torch.sigmoid(logits).tolist()):
                        cache[k] = float(p)
                    _dirty += len(b)
                    if verbose and (i // batch_size) % 50 == 0:
                        print(f"  [semantic] {i + len(b)}/{len(uniq)}", flush=True)
        else:
            for k, _, _ in uniq:
                cache[k] = NEUTRAL
        _flush()

    return {_key(c, r): cache.get(_key(c, r), NEUTRAL) for c, r in pairs}


def score_pair(content: str, root: str) -> float:
    """单条分数（命中缓存时 O(1)；未命中则单条推理，预热后不会发生）。"""
    if not content or not root:
        return NEUTRAL
    k = _key(content, root)
    cache = _load_cache()
    if k in cache:
        return float(cache[k])
    out = score_pairs([(content, root)])
    return float(out.get(k, NEUTRAL))


def cache_size() -> int:
    return len(_load_cache())
