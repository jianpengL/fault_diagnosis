"""基线系统 B1-B3 与本文方法 B4-B6 的统一实现。

对应开题报告 §4.6.2 基线系统表。
所有系统共享相同 LLM、工具环境、日志数据，仅关键模块不同。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.thresholds import DEFAULT_PARAMS
from src.agent.react_agent import ReActAgent
from src.evidence_graph.builder import EvidenceGraphBuilder
from src.evidence_graph.models import EvidenceGraph
from src.gnn.inference import gnn_enhance_graph
from src.scoring.sufficiency import sufficiency_score, sufficiency_label
from src.vrc.certifier import certify, VRCReport
from src.vrc.joint_verdict import joint_verdict, Verdict


@dataclass
class DiagnosisResult:
    system: str
    root_cause: str
    label: str                 # SUFFICIENT / INSUFFICIENT
    score: float
    verdict: str
    k_min: float = float("inf")
    confidence: float = 1.0
    flip_set: Optional[list[str]] = None
    n_tool_calls: int = 0
    evidence_count: int = 0


def _run_agent_and_build(desc: str, params: dict, use_rag: bool = False,
                         max_steps: int = 8) -> tuple[EvidenceGraph, int, str]:
    agent = ReActAgent(max_steps=max_steps)
    state = agent.run(desc)
    builder = EvidenceGraphBuilder(params=params)
    G = builder.build(desc, state["root_cause"], state["evidence"])
    return G, state["tool_call_count"], state["root_cause"]


# ===== B1: 原生 ReAct（无证据模型，直接用 LLM 判充分） =====
def run_b1(desc: str, params: dict | None = None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params)
    # B1 不用 SufficiencyScore，用简单规则：有证据即 SUFFICIENT
    label = "SUFFICIENT" if G.number_of_edges() >= 3 else "INSUFFICIENT"
    return DiagnosisResult("B1", root, label, 0.0, label, n_tool_calls=n_calls,
                           evidence_count=G.number_of_edges())


# ===== B2: Self-Reflect（LLM 语义反思判充分） =====
def run_b2(desc: str, params: dict | None = None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params)
    label = _self_reflect(G, root)
    return DiagnosisResult("B2", root, label, 0.0, label, n_tool_calls=n_calls,
                           evidence_count=G.number_of_edges())


def _self_reflect(G: EvidenceGraph, root: str) -> str:
    """B2 反思判定。

    settings.llm.enabled=True 时调用真实 LLM（reflect.yaml Prompt，
    OpenAI 兼容端点）；失败回退模拟口径（支持边数阈值），保证 E8
    等实验在无 LLM 环境下口径不变（enabled=False 走模拟器）。
    """
    from config.settings import settings
    if not settings.llm.enabled:
        # 模拟 LLM 反思：证据多即判 SUFFICIENT（有幻觉风险）
        return "SUFFICIENT" if len(G.supports()) >= 3 else "INSUFFICIENT"

    from src.evidence_graph.builder import _load_prompt
    from src.llm_client import LLMError, chat, extract_json
    evidence_list = "\n".join(
        f"- [{n['data'].relation.value}] {n['data'].content}"
        for _, n in G.graph.nodes(data=True)
        if n.get("kind") == "evidence")[:3000]
    prompt = _load_prompt("reflect").format(root_cause=root,
                                            evidence_list=evidence_list)
    try:
        text = chat([{"role": "user", "content": prompt}], max_tokens=512)
        data = extract_json(text)
        label = str(data.get("verdict", data.get("label", ""))).upper()
        if label not in ("SUFFICIENT", "INSUFFICIENT"):
            raise LLMError(f"非法反思结论: {label}")
        return label
    except (LLMError, KeyError, ValueError):
        # 反思失败回退模拟口径
        return "SUFFICIENT" if len(G.supports()) >= 3 else "INSUFFICIENT"


# ===== B3: ReAct + RAG =====
def run_b3(desc: str, params: dict | None = None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params, use_rag=True)
    n_support = len(G.supports())
    label = "SUFFICIENT" if n_support >= 4 else "INSUFFICIENT"
    return DiagnosisResult("B3", root, label, 0.0, label, n_tool_calls=n_calls,
                           evidence_count=G.number_of_edges())


# ===== B4: 本文-Score（证据图 + SufficiencyScore，无 VRC/GNN） =====
def run_b4(desc: str, params: dict | None = None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params)
    score = sufficiency_score(G, params=params)
    label = sufficiency_label(score, params)
    return DiagnosisResult("B4", root, label, score, label,
                           n_tool_calls=n_calls, evidence_count=G.number_of_edges())


# ===== B5: 本文-VRC（+ VRC 认证 + 联合判决，无 GNN） =====
def run_b5(desc: str, params: dict | None = None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    G, n_calls, root = _run_agent_and_build(desc, params)
    rep = certify(G, params)
    return DiagnosisResult("B5", root, rep.label, rep.score, rep.verdict.value,
                           k_min=rep.k_min, confidence=rep.confidence,
                           flip_set=rep.flip_set,
                           n_tool_calls=n_calls, evidence_count=G.number_of_edges())


# ===== B6: 本文-完整（GNN + 可学习参数 + VRC + RL 策略） =====
def run_b6(desc: str, params: dict | None = None,
           gnn_model=None, policy=None) -> DiagnosisResult:
    params = params or dict(DEFAULT_PARAMS)
    agent = ReActAgent(max_steps=8, policy=policy)
    state = agent.run(desc)
    builder = EvidenceGraphBuilder(params=params)
    G = builder.build(desc, state["root_cause"], state["evidence"])
    # GNN 降权
    G_prime, _ = gnn_enhance_graph(G, gnn_model)
    rep = certify(G_prime, params)
    return DiagnosisResult("B6", rep.root_cause if hasattr(rep, 'root_cause') else state["root_cause"],
                           rep.label, rep.score, rep.verdict.value,
                           k_min=rep.k_min, confidence=rep.confidence,
                           flip_set=rep.flip_set,
                           n_tool_calls=state["tool_call_count"],
                           evidence_count=G_prime.number_of_edges())


BASELINE_RUNNERS = {
    "B1": run_b1, "B2": run_b2, "B3": run_b3,
    "B4": run_b4, "B5": run_b5, "B6": run_b6,
}
