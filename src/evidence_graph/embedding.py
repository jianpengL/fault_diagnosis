"""句子嵌入管线：all-MiniLM-L6-v2 (384 维) → PCA → 64 维。

对应开题报告 §3.1.2（节点嵌入特征）。设计要点：
- 磁盘缓存（sha1(text) → 64 维向量）：建图逐边调用，缓存后重跑秒级完成
- PCA 只拟合一次并保存（outputs/models/embedding_pca.npz），
  保证训练 / 推理 / 实验使用同一投影矩阵
- sentence-transformers 不可用（离线环境）时退化为确定性 hash 嵌入，
  并打印警告——管线不中断，但语义特征退化为伪随机
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import settings

# 国内网络默认走 HF 镜像（用户显式设置了 HF_ENDPOINT 时尊重用户设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# numpy 泛型别名：ndarray 必须带参数（pyright strict 要求）
NDArr = np.ndarray[Any, np.dtype[Any]]

EMBED_DIM = 64
RAW_DIM = 384            # all-MiniLM-L6-v2 输出维度
MODEL_NAME = "all-MiniLM-L6-v2"

_lock = threading.Lock()
_model = None
_pca_mean: NDArr | None = None
_pca_components: NDArr | None = None
_cache: dict[str, list[float]] = {}
_degraded = False        # True = 退化为 hash 嵌入

_CACHE_PATH = Path("data/cache/text_embeddings.json")
_pca_path: Path | None = None  # 惰性：settings.paths 在 import 期未必就绪


def _paths() -> tuple[Path, Path]:
    global _pca_path
    cache = _CACHE_PATH
    pca = _pca_path or Path(settings.paths.models_dir) / "embedding_pca.npz"
    _pca_path = pca
    cache.parent.mkdir(parents=True, exist_ok=True)
    pca.parent.mkdir(parents=True, exist_ok=True)
    return cache, pca


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _load_model():
    global _model, _degraded
    if _model is not None or _degraded:
        return _model
    # 模型已在本地 HF 缓存，强制离线避免联网重试拖慢启动（25s×5 次超时）
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    except Exception as st_err:
        # ST 6.x / transformers 5.x 对旧 ST 模型的 processor 推断存在
        # 兼容 bug（"Unrecognized processing class"）。绕过 ST，直接用
        # transformers AutoModel + mean pooling（与 ST 对该模型的默认
        # 池化方式一致），保证嵌入向量与既有 PCA 投影兼容。
        try:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL_NAME)
            net = AutoModel.from_pretrained(MODEL_NAME)
            net.eval()
            _model = _HFWrapper(net, tok)
            print("[embedding] SentenceTransformer 不可用"
                  f"({type(st_err).__name__})，改用 transformers AutoModel")
        except Exception as e:
            print(f"[embedding] 警告: {MODEL_NAME} 不可用({e})，退化为 hash 嵌入")
            _degraded = True
    return _model


class _HFWrapper:
    """transformers AutoModel 的最小 encode 接口（mean pooling + L2 归一化，
    与 sentence-transformers 对 MiniLM 的默认行为一致）。"""

    def __init__(self, net, tok):
        self.net = net
        self.tok = tok

    def encode(self, texts, batch_size: int = 128, convert_to_numpy: bool = True,
               **_) -> NDArr:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [str(t) for t in texts[i:i + batch_size]]
                enc = self.tok(batch, padding=True, truncation=True,
                               max_length=128, return_tensors="pt")
                hidden = self.net(**enc).last_hidden_state          # (B, L, H)
                mask = enc["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                emb = summed / counts
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                out.append(emb.numpy())
        return np.vstack(out)


def _hash_embedding(text: str) -> NDArr:
    """确定性伪嵌入（离线 fallback）。"""
    rng = np.random.default_rng(int(_sha1(text)[:12], 16))
    vec = rng.standard_normal(RAW_DIM)
    return vec / (np.linalg.norm(vec) or 1.0)


def _load_pca() -> bool:
    global _pca_mean, _pca_components
    if _pca_mean is not None:
        return True
    _, pca_path = _paths()
    if pca_path.exists():
        data = np.load(pca_path)
        _pca_mean = data["mean"]
        _pca_components = data["components"]
        return True
    return False


def _fit_pca(raw: NDArr) -> None:
    """用全部原始嵌入拟合 PCA 并保存（只应调用一次）。"""
    global _pca_mean, _pca_components
    mean = raw.mean(axis=0)
    centered = raw - mean
    # 幂迭代法求前 EMBED_DIM 主成分（避免强依赖 sklearn，n=384 很快）
    cov = centered.T @ centered / max(len(centered) - 1, 1)
    comps = []
    cov_work = cov.copy()
    for _ in range(EMBED_DIM):
        v = np.random.default_rng(0).standard_normal(cov_work.shape[0])
        for _ in range(64):
            v = cov_work @ v
            v /= np.linalg.norm(v) or 1.0
        lam = v @ cov_work @ v
        comps.append(v)
        cov_work = cov_work - lam * np.outer(v, v)
    mean32 = mean.astype(np.float32)
    comps32 = np.array(comps, dtype=np.float32)
    _pca_mean = mean32
    _pca_components = comps32
    _, pca_path = _paths()
    np.savez(pca_path, mean=mean32, components=comps32)


def _cache_load() -> None:
    cache_path, _ = _paths()
    if _cache or not cache_path.exists():
        return
    with open(cache_path, encoding="utf-8") as f:
        _cache.update(json.load(f))


def _cache_save() -> None:
    cache_path, _ = _paths()
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(_cache, f)


import atexit

_last_save = 0.0


def _cache_maybe_save(force: bool = False) -> None:
    """节流保存：30s 内最多写一次，避免逐边小批次反复重写大 JSON。"""
    global _last_save
    import time as _time
    now = _time.time()
    if force or (now - _last_save > 30 and _cache):
        _cache_save()
        _last_save = now


atexit.register(_cache_maybe_save, True)


def embed_texts(texts: list[str], fit: bool = False) -> dict[str, list[float]]:
    """批量嵌入，返回 {sha1(text): 64维向量}。

    fit=True 时忽略缓存、全量重编码并用本批原始嵌入**重新拟合** PCA
    （覆盖旧投影矩阵——用于建库/重建，保证 PCA 基于全量语料）；
    fit=False 时要求 PCA 已存在，否则退化为 hash 嵌入并警告。
    """
    global _degraded
    with _lock:
        _cache_load()
        uniq = {t: _sha1(t) for t in texts}
        if fit:
            # 重新拟合 PCA：全部文本强制重编码，保证投影矩阵基于全量语料
            missing = sorted(set(uniq.values()))
        else:
            missing = sorted({h for h in uniq.values() if h not in _cache})
        if missing:
            model = _load_model()
            if not _degraded and model is not None:
                raw = model.encode(missing, batch_size=128,
                                               show_progress_bar=len(missing) > 500,
                                               convert_to_numpy=True)
                use_pca = True
                if fit:
                    _fit_pca(raw)          # 重新拟合并覆盖保存
                elif not _load_pca():
                    print("[embedding] 警告: PCA 未拟合，本批退化为 hash 嵌入")
                    _degraded = True
                    use_pca = False
                if use_pca and _pca_mean is not None and _pca_components is not None:
                    proj = (raw - _pca_mean) @ _pca_components.T
                    for h, vec in zip(missing, proj):
                        n = np.linalg.norm(vec) or 1.0
                        _cache[h] = [float(x) for x in vec / n]
            if _degraded:
                for h in missing:
                    vec = _hash_embedding(h)
                    _cache[h] = [float(x) for x in vec[:EMBED_DIM]]
            _cache_maybe_save()
        return {t: _cache[h] for t, h in uniq.items()}


def embed_one(text: str) -> list[float]:
    """单条嵌入（建图接口，与旧 _simple_embedding 签名兼容）。"""
    return embed_texts([text])[text]
