"""LangGraph Agent 状态定义。

对应开题报告模块 A。状态在 ReAct 循环各节点间传递。
若未安装 LangGraph，状态用 dataclass 承载，同时支持属性访问与
下标访问（__getitem__/__setitem__），保证两种代码风格都能运行。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from langgraph.graph import StateGraph, END
    from typing_extensions import TypedDict

    class AgentState(TypedDict, total=False):
        fault_description: str
        fault_type: str
        filtered_tools: list[str]
        messages: list[dict[str, str]]
        evidence: list[dict[str, Any]]
        root_cause: str
        tool_call_count: int
        max_steps: int
        verdict: Optional[str]
    _HAS_LANGGRAPH = True
except Exception:
    _HAS_LANGGRAPH = False

    @dataclass
    class AgentState:
        """支持属性访问与下标访问的兼容状态。"""
        fault_description: str = ""
        fault_type: str = ""
        filtered_tools: list[str] = field(default_factory=list)
        messages: list[dict[str, str]] = field(default_factory=list)
        evidence: list[dict[str, Any]] = field(default_factory=list)
        root_cause: str = ""
        tool_call_count: int = 0
        max_steps: int = 8
        verdict: Optional[str] = None

        def __getitem__(self, key: str):
            return getattr(self, key)

        def __setitem__(self, key: str, value: Any):
            setattr(self, key, value)

        def get(self, key: str, default=None):
            return getattr(self, key, default)


def new_state(fault_description: str, max_steps: int = 8) -> AgentState:
    if _HAS_LANGGRAPH:
        return {
            "fault_description": fault_description,
            "fault_type": "",
            "filtered_tools": [],
            "messages": [],
            "evidence": [],
            "root_cause": "",
            "tool_call_count": 0,
            "max_steps": max_steps,
            "verdict": None,
        }
    return AgentState(fault_description=fault_description, max_steps=max_steps)
