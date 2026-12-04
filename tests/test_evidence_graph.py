"""测试：证据图数据结构与扰动。"""
from src.evidence_graph.models import (
    EvidenceGraph, EvidenceNode, EvidenceSource, EvidenceType, Relation,
)
from experiments.data.dataset import generate_synthetic_samples, build_evidence_graph_from_sample
from config.thresholds import DEFAULT_PARAMS


def test_graph_construction():
    G = EvidenceGraph("OOM")
    ev = EvidenceNode(eid="e1", source=EvidenceSource.RAW_LOG,
                      e_type=EvidenceType.DIRECT_SYMPTOM, content="ERROR oom",
                      relation=Relation.SUPPORTS, confidence=0.8)
    G.add_evidence(ev)
    assert G.number_of_edges() == 1
    assert len(G.supports()) == 1


def test_graph_copy_independence():
    G = EvidenceGraph("OOM")
    G.add_evidence(EvidenceNode(eid="e1", source=EvidenceSource.RAW_LOG,
                                 e_type=EvidenceType.DIRECT_SYMPTOM,
                                 content="x", relation=Relation.SUPPORTS,
                                 confidence=0.8))
    G2 = G.copy()
    G2.remove_edge_to_root("e1")
    assert G.number_of_edges() == 1
    assert G2.number_of_edges() == 0


def test_synthetic_sample_build():
    samples = generate_synthetic_samples(n_per_type=5, seed=1)
    assert len(samples) == 25
    s = samples[0]
    G = build_evidence_graph_from_sample(s, DEFAULT_PARAMS)
    assert G.number_of_edges() >= 1
