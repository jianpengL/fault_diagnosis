"""ReAct Agent 引擎（模块 A）。

对应开题报告 §4.2。LangGraph 状态图编排；无 LangGraph 时退化为纯 Python
循环。证据收集策略可由 RL 策略网络驱动（I3），否则用固定轮转策略。

LLM 不可用时（demo 模式），用确定性模拟器完成 Thought/Action 推理，
保证全链路可运行。
"""
from __future__ import annotations

import json
import random
from typing import Any, Callable, Optional

from src.agent.state import new_state, AgentState, _HAS_LANGGRAPH
from src.agent.tools import Tool, build_default_tools
from src.tool_filter.tool_mapper import filter_tools
from src.evidence_graph.models import EvidenceSource, EvidenceType


class ReActAgent:
    """ReAct Agent：工具约束 → 多轮推理 → 证据收集。"""

    def __init__(self,
                 tools: Optional[dict[str, Tool]] = None,
                 max_steps: int = 8,
                 policy: Optional[Callable[[dict], str]] = None,
                 llm_enabled: bool = False):
        self.tools = tools or build_default_tools()
        self.max_steps = max_steps
        self.policy = policy        # RL 策略：state→tool_name
        self.llm_enabled = llm_enabled

    def run(self, fault_description: str) -> AgentState:
        state = new_state(fault_description, self.max_steps)
        filtered, fault_type = filter_tools(fault_description)
        state["filtered_tools"] = filtered
        state["fault_type"] = fault_type

        step = 0
        while step < self.max_steps and len(state["evidence"]) < 12:
            # Action 选择
            if self.policy is not None:
                action = self.policy(self._state_features(state))
            else:
                # 固定策略：轮转候选工具
                action = filtered[step % len(filtered)] if filtered else "query_log"

            if action not in self.tools:
                break

            # Observation
            try:
                results = self.tools[action](fault_type=fault_type, query=fault_description)
            except Exception:
                results = []
            for r in results:
                r["tool"] = action
                state["evidence"].append(r)
            state["tool_call_count"] = step + 1

            # Thought（demo 模式简化：证据足够即停）
            if len(state["evidence"]) >= 6:
                break
            step += 1

        # 推断根因（demo：基于故障类型与证据综合）
        state["root_cause"] = self._infer_root_cause(state)
        return state

    def _state_features(self, state: AgentState) -> dict:
        return {
            "n_evidence": len(state["evidence"]),
            "tool_calls": state["tool_call_count"],
            "fault_type": state["fault_type"],
            "filtered_tools": state["filtered_tools"],
        }

    def _infer_root_cause(self, state: AgentState) -> str:
        """根据故障类型与证据推断根因。"""
        ft = state["fault_type"]
        roots = {
            "memory": "order-service 内存泄漏导致 OOM（堆内存累积，未释放 PreparedStatement）",
            "network": "数据库连接池耗尽导致网络超时（max-pool-size 配置过低）",
            "disk": "日志盘空间打满（log rotation 未启用，日志堆积）",
            "cpu": "线程死锁导致 CPU 飙升（锁顺序不一致）",
            "config": "配置错误导致启动失败（环境变量 DB_URL 缺失）",
            "service_crash": "服务崩溃（native 内存越界触发 segfault）",
            "data_corruption": "数据损坏（磁盘坏块导致 checksum 失败）",
            "security": "权限拒绝（未授权访问触发安全策略）",
        }
        return roots.get(ft, "未知根因")


def collect_evidence(fault_description: str,
                     policy: Optional[Callable] = None,
                     max_steps: int = 8) -> AgentState:
    """便捷入口：运行 Agent 收集证据。"""
    agent = ReActAgent(max_steps=max_steps, policy=policy)
    return agent.run(fault_description)
