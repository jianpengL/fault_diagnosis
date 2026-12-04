"""工具-故障映射矩阵：根据故障类型动态裁剪候选工具集。

对应开题报告 §4.2 工具约束模块。作为 Agent 前置过滤层，减少无效调用。
"""
from __future__ import annotations

from src.agent.tools import Tool, build_default_tools
from src.tool_filter.fault_classifier import classify_fault


def filter_tools(fault_description: str,
                 all_tools: dict[str, Tool] | None = None,
                 theta_relevance: float = 0.3) -> tuple[list[str], str]:
    """返回与故障类型最相关的工具名列表。

    工具的 fault_types 含当前故障类型即入选。
    """
    all_tools = all_tools or build_default_tools()
    fc = classify_fault(fault_description)
    filtered = [
        name for name, tool in all_tools.items()
        if fc.fault_type in tool.fault_types
    ]
    if not filtered:
        filtered = list(all_tools.keys())
    return filtered, fc.fault_type
