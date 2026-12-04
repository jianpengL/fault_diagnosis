"""Hindsight 风格异构记忆图的数据层（真实数据，无虚构节点）。

记忆节点 = 从 4000 条真实 BGL/HDFS 样本中分层抽样的样本记忆；
链接 = 四类真实关联维度上两两计算的共现强度：
  semantic  语义：故障描述英文模板词 Jaccard
  temporal  时间：同数据集内会话顺序邻近（样本池窗口代理）
  entity    实体：共享 blk_/BGL node/组件等真实实体
  causal    因果：同故障类型（根因类别一致，加权）

产出 nodes/links 供前端 D3 力导向渲染。
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

import streamlit as st

from experiments.data.dataset import load_processed_samples

TYPE_COLORS = {
    "semantic": "#3b82f6",   # 语义 蓝
    "temporal": "#06b6d4",   # 时间 青
    "entity": "#f59e0b",     # 实体 橙
    "causal": "#a855f7",     # 因果 紫
}
TYPE_LABELS = {"semantic": "语义", "temporal": "时间",
               "entity": "实体", "causal": "因果"}

_ENT_RE = re.compile(
    r"blk_-?\d+|R\d{2}-M\d-[A-Z0-9:_-]+|dfs\.[A-Za-z]+|[A-Z]{5,}")
_WORD_RE = re.compile(r"[a-z_]{4,}")
_STOP = {
    "error", "block", "node", "data", "warn", "info", "hdfs", "bgl", "with",
    "from", "that", "this", "have", "failed", "failure", "trigger", "report",
    "during", "while", "when", "were", "been", "will", "into", "than", "then",
}


def _entities(s) -> set[str]:
    text = f"{s.fault_description} {s.root_cause}"
    return {m.lower() for m in _ENT_RE.findall(text)}


def _tokens(s) -> set[str]:
    return {w for w in _WORD_RE.findall(s.fault_description.lower())
            if w not in _STOP}


def _session_idx(s) -> int:
    tail = s.sample_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


@st.cache_data(ttl="1h", show_spinner="构建异构记忆图…")
def build_memory_graph(n_memories: int = 200, seed: int = 42,
                       max_links: int = 6000) -> dict:
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    rng = random.Random(seed)

    # 分层抽样：按数据集各半、层内按充分性等级比例，保证四类都出现
    picked: list = []
    for ds in ("hdfs", "bgl"):
        group = [s for s in pool if s.dataset == ds]
        by_level: dict[int, list] = defaultdict(list)
        for s in group:
            by_level[s.sufficiency_level].append(s)
        quota = n_memories // 2
        taken = []
        for lv in sorted(by_level):
            k = round(quota * len(by_level[lv]) / len(group))
            taken += rng.sample(by_level[lv], min(k, len(by_level[lv])))
        taken = rng.sample(taken, min(quota, len(taken)))
        picked += taken
    picked = picked[:n_memories]

    E = [_entities(s) for s in picked]
    T = [_tokens(s) for s in picked]
    I = [_session_idx(s) for s in picked]
    DS = [s.dataset for s in picked]
    FT = [s.fault_type for s in picked]

    links: list[dict] = []
    for i in range(len(picked)):
        for j in range(i + 1, len(picked)):
            parts: dict[str, float] = {}

            shared = E[i] & E[j]
            if shared:
                parts["entity"] = min(1.0, 0.35 + 0.22 * len(shared))

            if T[i] and T[j]:
                jac = len(T[i] & T[j]) / len(T[i] | T[j])
                if jac > 0.15:
                    parts["semantic"] = min(1.0, jac * 1.6)

            if DS[i] == DS[j]:
                d = abs(I[i] - I[j])
                if 0 < d <= 120:
                    parts["temporal"] = 0.6 * (1 - d / 120)

            if FT[i] == FT[j]:
                parts["causal"] = 0.30

            if not parts:
                continue
            # 主导维度决定链接类型；权重为四维加权和
            ltype = max(parts, key=parts.get)
            w = (0.38 * parts.get("entity", 0)
                 + 0.28 * parts.get("semantic", 0)
                 + 0.16 * parts.get("temporal", 0)
                 + 0.18 * parts.get("causal", 0))
            if w < 0.03:
                continue
            links.append({"s": i, "t": j, "w": round(w, 4), "ty": ltype,
                          "p": parts})

    links.sort(key=lambda e: e["w"], reverse=True)
    links = links[:max_links]

    # 节点主导类型 = 其参与链接中各维累计强度最大者（无链接时按实体线索）
    acc = [defaultdict(float) for _ in picked]
    degree = [0] * len(picked)
    for e in links:
        for idx in (e["s"], e["t"]):
            degree[idx] += 1
            for k, v in e["p"].items():
                acc[idx][k] += v
    # 按各维度的全局总量归一化后再取主导类型：避免链接数多的维度
    # （语义）吞掉全部节点，使四类记忆角色在网络中都可辨识
    gsum = {k: 1e-9 for k in TYPE_COLORS}
    for a in acc:
        for k, v in a.items():
            gsum[k] += v
    nodes = []
    for i, s in enumerate(picked):
        ntype = (max(acc[i], key=lambda k: acc[i][k] / gsum[k])
                 if acc[i] else ("entity" if E[i] else "semantic"))
        nodes.append({
            "i": i,
            "id": s.sample_id,
            "n": s.sample_id.rsplit("_", 1)[-1],
            "ty": ntype,
            "d": degree[i],
            "ds": s.dataset,
            "lv": s.sufficiency_level,
            "ft": s.fault_type,
            "desc": s.fault_description[:160],
            "root": s.root_cause[:120],
            "ent": sorted(E[i])[:4],
        })

    # 前端只需 s/t/w/y，去掉服务端中间量 p（四维明细，约省 40% payload）
    links = [{k: e[k] for k in ("s", "t", "w", "ty")} for e in links]
    ws = [e["w"] for e in links]
    return {
        "nodes": nodes, "links": links,
        "meta": {
            "n_memories": len(nodes), "n_links": len(links),
            "w_min": round(min(ws), 4) if ws else 0,
            "w_max": round(max(ws), 4) if ws else 1,
            "source": "真实样本池分层抽样（seed=42）；链接=语义/时间/实体/因果四维真实共现",
            "colors": TYPE_COLORS, "labels": TYPE_LABELS,
        },
    }
