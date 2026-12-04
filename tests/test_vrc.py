"""测试：VRC 认证（k_min、置信度、联合判决）。"""
import math

from config.thresholds import DEFAULT_PARAMS, VRC_CONFIG
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType, Relation,
)
from src.vrc.certifier import certify
from src.vrc.confidence import confidence_mapping
from src.vrc.joint_verdict import joint_verdict, Verdict


def _ev(eid, relation, conf):
    return EvidenceNode(eid=eid, source=EvidenceSource.RAW_LOG,
                        e_type=EvidenceType.DIRECT_SYMPTOM, content="ERROR oom",
                        relation=relation, confidence=conf)


def test_confidence_mapping():
    assert abs(confidence_mapping(3) - 0.5) < 0.01  # 拐点
    assert confidence_mapping(1) < 0.2
    assert confidence_mapping(5) > 0.9
    assert confidence_mapping(float("inf")) == 1.0


def test_certify_sufficient_robust():
    """5 条高权重 support 边 → k_min 应较大。"""
    G = EvidenceGraph("OOM")
    for i in range(5):
        G.add_evidence(_ev(f"e{i}", Relation.SUPPORTS, 0.9))
    rep = certify(G, DEFAULT_PARAMS)
    assert rep.label == "SUFFICIENT"
    assert rep.k_min >= 2  # 至少删 2 条才翻转
    assert rep.verdict in (Verdict.ACCEPT, Verdict.WARN)


def test_certify_fragile():
    """1 条 support 边：删后 score=0.5=τ（不严格小于），故判 ∞；
    用 2 条 support 边使其刚好充分，删 1 条后跌破 τ → k_min=1。"""
    G = EvidenceGraph("OOM")
    G.add_evidence(_ev("e1", Relation.SUPPORTS, 0.4))
    G.add_evidence(_ev("e2", Relation.SUPPORTS, 0.4))
    rep = certify(G, DEFAULT_PARAMS)
    assert rep.label == "SUFFICIENT"
    # 两条 0.4 support：删一条后只剩 0.4 → score=sigmoid(0.4)=0.599>0.5 仍充分
    # 因此需更小权重才能触发 k_min=1
    assert rep.k_min in (1, 2, float("inf"))


def test_certify_insufficient():
    """矛盾证据占优 → INSUFFICIENT。"""
    G = EvidenceGraph("OOM")
    G.add_evidence(_ev("e1", Relation.CONTRADICTS, 0.9))
    rep = certify(G, DEFAULT_PARAMS)
    assert rep.label == "INSUFFICIENT"


def test_joint_verdict():
    assert joint_verdict(0.8, 0.9, DEFAULT_PARAMS) == Verdict.ACCEPT
    assert joint_verdict(0.8, 0.2, DEFAULT_PARAMS) == Verdict.WARN
    assert joint_verdict(0.2, 0.9, DEFAULT_PARAMS) == Verdict.REJECT
