"""证据图构建器（模块 B）。

对应开题报告 §4.2。将 Agent 收集的原始证据经 LLM 关系抽取 + 4 因子评分
组装为证据图。LLM 不可用时用确定性规则做关系抽取（demo 模式）。
"""
from __future__ import annotations

from typing import Any

import yaml

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType, Relation,
    ROOT_NODE_ID,
)
from src.scoring.factors import score_evidence
from experiments.data.dataset import _simple_embedding


def _load_prompt(name: str) -> str:
    path = settings.paths.prompts_dir / f"{name}.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f).get("template", "")
    return ""


def rule_based_relation(content: str, root_cause: str) -> tuple[Relation, float]:
    """确定性关系抽取（demo 模式替代 LLM）。

    基于关键词与根因匹配度判断 supports/contradicts/irrelevant。
    """
    content_l = content.lower()
    root_l = root_cause.lower()
    # 关键词重合度
    root_tokens = set(root_l.replace("（", " ").replace("）", " ").split())
    content_tokens = set(content_l.split())
    overlap = len(root_tokens & content_tokens) / max(len(root_tokens), 1)

    if any(w in content_l for w in ["error", "fatal", "oom", "timeout", "deadlock",
                                    "no space", "killed", "failed", "panic"]):
        return Relation.SUPPORTS, max(0.6, overlap)
    if "warn" in content_l:
        return Relation.SUPPORTS, 0.55
    if any(w in content_l for w in ["info", "routine", "health check ok", "normal"]):
        return Relation.IRRELEVANT, 0.3
    if any(w in content_l for w in ["历史案例", "hist"]) and overlap > 0.1:
        return Relation.SUPPORTS, 0.6
    if "知识库" in content:
        return Relation.IRRELEVANT, 0.4
    if overlap > 0.2:
        return Relation.SUPPORTS, 0.5
    return Relation.IRRELEVANT, 0.3


class EvidenceGraphBuilder:
    """证据图构建器：原始证据 → 关系抽取 → 评分 → 组装图。"""

    def __init__(self, params: dict[str, float] | None = None,
                 use_llm: bool = False):
        self.params = params or dict(DEFAULT_PARAMS)
        self.use_llm = use_llm and settings.llm.enabled
        self.prompt = _load_prompt("relation_extract") if self.use_llm else ""

    def build(self, fault_description: str, root_cause: str,
              raw_evidence: list[dict[str, Any]],
              fault_time: float | None = None) -> EvidenceGraph:
        import time as _t
        ft = fault_time or _t.time()
        G = EvidenceGraph(root_cause, fault_time=ft)
        root_emb = _simple_embedding(root_cause)
        G.graph.nodes[ROOT_NODE_ID]["embedding"] = root_emb

        for i, r in enumerate(raw_evidence):
            content = r.get("content", "")
            # 关系抽取
            if self.use_llm:
                relation, llm_conf = self._llm_extract(content, root_cause)
            else:
                relation, llm_conf = rule_based_relation(content, root_cause)

            ev = EvidenceNode(
                eid=f"ev_{i}",
                source=EvidenceSource(r.get("source", "原始日志")),
                e_type=EvidenceType(r.get("e_type", "直接症状")),
                content=content,
                relation=relation,
                timestamp=r.get("timestamp", ft),
                llm_confidence=llm_conf,
                embedding=_simple_embedding(content),
                extraction_method="llm" if self.use_llm else "rule",
            )
            ev.confidence = score_evidence(ev, root_emb, ft, self.params)
            G.add_evidence(ev)
        return G

    def _llm_extract(self, content: str, root_cause: str) -> tuple[Relation, float]:
        """调用 LLM 做关系抽取（OpenAI 兼容端点：vLLM/Ollama）。

        解析失败或服务不可用时回退 rule_based_relation（与 demo 口径
        一致），保证链路永不中断。
        """
        from src.llm_client import LLMError, chat, extract_json
        prompt = self.prompt.format(root_cause=root_cause,
                                    evidence_content=content,
                                    evidence_source="agent")
        try:
            text = chat([{"role": "user", "content": prompt}],
                        max_tokens=256)
            data = extract_json(text)
            rel = str(data["relation"]).lower().strip()
            if rel not in ("supports", "contradicts", "irrelevant"):
                raise LLMError(f"非法 relation: {rel}")
            conf = min(max(float(data.get("confidence", 0.5)), 0.0), 1.0)
            return Relation(rel), conf
        except (LLMError, KeyError, TypeError, ValueError):
            return rule_based_relation(content, root_cause)
