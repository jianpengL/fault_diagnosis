"""端到端 demo：故障描述 → ReAct证据收集 → GNN降权 → VRC认证 → 报告。

无需 BGL/HDFS 数据集与 Ollama 即可运行（合成数据 + 确定性模拟器）。

用法：
    python demo.py
    python demo.py --desc "数据库连接超时，订单服务报 Connection timed out"
"""
from __future__ import annotations

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中（支持从任意目录运行）
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import pprint

from config.settings import settings
from config.thresholds import DEFAULT_PARAMS
from src.agent.react_agent import ReActAgent
from src.evidence_graph.builder import EvidenceGraphBuilder
from src.vrc.certifier import certify

# GNN 依赖 PyTorch：缺失时自动降级为「跳过 GNN」，保证 demo 仍可端到端运行。
try:
    from src.gnn.inference import gnn_enhance_graph
    _GNN_IMPORT_ERROR: str | None = None
except ModuleNotFoundError as _gnn_exc:
    gnn_enhance_graph = None  # type: ignore[assignment]
    _GNN_IMPORT_ERROR = str(_gnn_exc)


def run_demo(fault_description: str,
             params: dict | None = None,
             use_gnn: bool = True,
             use_llm: bool = False) -> dict:
    """端到端诊断流水线。"""
    params = params or dict(DEFAULT_PARAMS)
    print(f"\n{'='*70}")
    print(f"故障描述：{fault_description}")
    print(f"{'='*70}")

    # 模块A：ReAct Agent 证据收集
    print("\n[1/4] ReAct Agent 收集证据...")
    agent = ReActAgent(max_steps=6)
    state = agent.run(fault_description)
    print(f"  故障类型: {state['fault_type']}")
    print(f"  候选工具: {state['filtered_tools']}")
    print(f"  收集证据: {len(state['evidence'])} 条, 工具调用 {state['tool_call_count']} 次")

    # 模块B：证据图构建
    print("\n[2/4] 证据图构建（关系抽取 + 4因子评分）...")
    builder = EvidenceGraphBuilder(params=params, use_llm=use_llm)
    G = builder.build(fault_description, state["root_cause"], state["evidence"])
    print(f"  根因假设 R: {G.root_cause}")
    print(f"  证据节点: {G.number_of_nodes()}, 边: {G.number_of_edges()}")
    print(f"  supports 边: {len(G.supports())}, contradicts 边: {len(G.contradicts())}")

    # 模块C：GNN 边质量检测（PyTorch 缺失时自动降级）
    suspicious_report = []
    if use_gnn and gnn_enhance_graph is None:
        print(f"\n[3/4] 跳过 GNN 检测（PyTorch 不可用：{_GNN_IMPORT_ERROR}）")
        use_gnn = False
    if use_gnn:
        print("\n[3/4] GNN 边质量检测（可疑边降权）...")
        G, suspicious_report = gnn_enhance_graph(G)
        if suspicious_report:
            print(f"  检出可疑边: {len(suspicious_report)} 条")
            for s in suspicious_report:
                print(f"    - {s.edge_id}: 可疑度={s.suspicious_prob:.3f} "
                      f"权重 {s.original_weight:.3f}→{s.new_weight:.3f}")
        else:
            print("  未检出可疑边")
    elif gnn_enhance_graph is not None:
        print("\n[3/4] 跳过 GNN 检测")

    # 模块D：VRC 认证
    print("\n[4/4] VRC 因果鲁棒性认证（零 LLM 参与）...")
    report = certify(G, params)
    print(f"\n{'─'*70}")
    print(f"  根因结论:       {report.root_cause}")
    print(f"  SufficiencyScore: {report.score:.4f}  ({report.label})")
    print(f"  k_min:          {report.k_min if report.k_min != float('inf') else '∞'}")
    print(f"  认证置信度:     {report.confidence:.4f}")
    print(f"  联合判决:       {report.verdict.value}")
    if report.flip_set:
        print(f"  关键边(flip_set): {report.flip_set}")
    if report.missing_evidence:
        print(f"  缺失方向: {report.missing_evidence}")
    if report.note:
        print(f"  备注: {report.note}")
    print(f"  得分轨迹: {[round(s,3) for s in report.scores_trace]}")
    print(f"{'─'*70}")

    return {
        "root_cause": report.root_cause,
        "vrc_report": report.to_dict(),
        "evidence_graph": G.to_dict(),
        "suspicious_edges": [
            {"edge_id": s.edge_id, "suspicious_prob": round(s.suspicious_prob, 4),
             "original_weight": round(s.original_weight, 4),
             "new_weight": round(s.new_weight, 4)}
            for s in suspicious_report
        ],
        "tool_call_count": state["tool_call_count"],
    }


DEMO_CASES = [
    "order-service 频繁 OOM 重启，堆内存持续上涨至 94%",
    "数据库连接超时，订单服务报 Connection timed out",
    "日志盘打满，服务无法写入数据，报 No space left on device",
    "CPU 负载飙升至 16，出现死锁告警",
    "服务启动失败，报 bean creation failed",
]


def main():
    parser = argparse.ArgumentParser(description="故障诊断因果鲁棒性认证 demo")
    parser.add_argument("--desc", default=None, help="故障描述（不填则跑 5 个样例）")
    parser.add_argument("--no-gnn", action="store_true", help="禁用 GNN 检测")
    parser.add_argument("--llm", action="store_true", help="启用 LLM（需 Ollama）")
    parser.add_argument("--save", default=None, help="结果保存路径")
    args = parser.parse_args()

    use_llm = args.llm or settings.llm.enabled

    if not args.no_gnn and gnn_enhance_graph is None:
        print(f"[警告] 当前环境缺少 PyTorch（{_GNN_IMPORT_ERROR}），本次运行将跳过 GNN 检测。")
        print("       启用 GNN：pip install torch，或切换到已配置环境运行")
        print("       conda run -n fault_diagnosis python demo.py\n")

    if args.desc:
        result = run_demo(args.desc, use_gnn=not args.no_gnn, use_llm=use_llm)
        if args.save:
            with open(args.save, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
    else:
        all_results = []
        for case in DEMO_CASES:
            r = run_demo(case, use_gnn=not args.no_gnn, use_llm=use_llm)
            all_results.append(r)
        if args.save:
            with open(args.save, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
