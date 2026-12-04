"""测试：4因子评分与 SufficiencyScore。"""
import math

from config.thresholds import DEFAULT_PARAMS
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType, Relation,
)
from src.scoring.factors import score_evidence, specificity_score
from src.scoring.sufficiency import sufficiency_score, sufficiency_label


def _make_ev(eid, content, relation, confidence):
    ev = EvidenceNode(eid=eid, source=EvidenceSource.RAW_LOG,
                      e_type=EvidenceType.DIRECT_SYMPTOM, content=content,
                      relation=relation, confidence=confidence)
    return ev


def test_specificity():
    assert specificity_score("ERROR Out of memory") > specificity_score("hello world")
    assert 0.0 <= specificity_score("") <= 1.0


def test_sufficiency_score():
    G = EvidenceGraph("OOM")
    for i in range(5):
        G.add_evidence(_make_ev(f"e{i}", "ERROR oom", Relation.SUPPORTS, 0.8))
    score = sufficiency_score(G, params=DEFAULT_PARAMS)
    assert 0.5 < score <= 1.0
    assert sufficiency_label(score, DEFAULT_PARAMS) == "SUFFICIENT"


def test_sufficiency_with_contradicts():
    G = EvidenceGraph("OOM")
    G.add_evidence(_make_ev("e1", "ERROR oom", Relation.SUPPORTS, 0.9))
    G.add_evidence(_make_ev("e2", "INFO ok normal", Relation.CONTRADICTS, 0.9))
    score = sufficiency_score(G, params=DEFAULT_PARAMS)
    # 强矛盾惩罚应拉低得分
    assert score < 0.5


def test_empty_graph():
    G = EvidenceGraph("test")
    assert 0.4 < sufficiency_score(G, params=DEFAULT_PARAMS) < 0.6
