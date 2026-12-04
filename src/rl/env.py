"""证据收集 MDP 环境（I3）。

对应开题报告 §4.5.2。
- 状态 s_t：证据图特征（8维）
- 动作 a_t：选择工具 ∈ T_filtered
- 奖励 r_t：r_final（根因正确） + r_robust（k_min 增量） + r_efficiency（效率惩罚）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from config.thresholds import RL_CONFIG
from src.evidence_graph.models import EvidenceGraph
from src.scoring.sufficiency import sufficiency_score
from src.vrc.certifier import certify


@dataclass
class RLEnvConfig:
    max_steps: int = RL_CONFIG["max_steps"]
    k_stall: int = RL_CONFIG["k_stall"]
    stall_eps: float = RL_CONFIG["stall_eps"]
    reward_weights: dict = field(default_factory=lambda: dict(RL_CONFIG["reward_weights"]))


class EvidenceCollectionEnv:
    """证据收集 MDP 环境。

    每条训练样本构建一个 episode：从空图开始，每步选工具、收集证据、
    更新图，终止时计算混合奖励。
    """

    def __init__(self, root_cause: str, ground_truth_correct: bool,
                 filtered_tools: list[str], params: dict[str, float],
                 cfg: Optional[RLEnvConfig] = None):
        self.root_cause = root_cause
        self.ground_truth_correct = ground_truth_correct
        self.filtered_tools = filtered_tools
        self.params = params
        self.cfg = cfg or RLEnvConfig()
        self.graph = EvidenceGraph(root_cause)
        self.tool_call_count = 0
        self.prev_k_min: float = 0.0
        self.no_progress_steps = 0
        self.done = False

    def reset(self) -> list[float]:
        self.graph = EvidenceGraph(self.root_cause)
        self.tool_call_count = 0
        self.prev_k_min = 0.0
        self.no_progress_steps = 0
        self.done = False
        return self._get_state()

    def _get_state(self) -> list[float]:
        score = sufficiency_score(self.graph, params=self.params)
        k_min = self._current_k_min()
        return [
            float(self.graph.number_of_nodes()),
            float(self.graph.number_of_edges()),
            self.graph.avg_edge_weight(),
            self.graph.support_ratio(),
            self.graph.contradict_ratio(),
            score,
            k_min if k_min != float("inf") else 6.0,
            float(self.tool_call_count),
        ]

    def _current_k_min(self) -> float:
        if self.graph.number_of_edges() == 0:
            return 0.0
        try:
            rep = certify(self.graph, self.params)
            return rep.k_min
        except Exception:
            return 0.0

    def step(self, action_idx: int, evidence_adder) -> tuple[list[float], float, bool]:
        """执行一步。

        动作空间：0..n_tools-1 选工具，n_tools 为终止动作 a_stop（主动终止）。
        evidence_adder: Callable[[str], list[EvidenceNode]]  按 tool 名返回证据
        """
        n_tools = len(self.filtered_tools)
        if action_idx > n_tools:
            return self._get_state(), -0.1, True
        if action_idx == n_tools:
            # 终止条件一：主动终止，结算最终奖励（r_final 判定 + 效率惩罚）
            self.done = True
            return self._get_state(), self._compute_reward(0.0), True

        tool_name = self.filtered_tools[action_idx]
        n_support_before = len(self.graph.supports())
        new_evs = evidence_adder(tool_name)
        for ev in new_evs:
            self.graph.add_evidence(ev)
        self.tool_call_count += 1

        # 计算 k_min 增量作为过程奖励
        cur_k = self._current_k_min()
        cur_k_finite = cur_k if cur_k != float("inf") else 6.0
        prev_k_finite = self.prev_k_min if self.prev_k_min != float("inf") else 6.0
        k_delta = cur_k_finite - prev_k_finite
        self.prev_k_min = cur_k

        # 终止条件三：停滞终止（k_min 无增量且无新 supports 边，连续 k_stall 步）
        stalled = (k_delta <= self.cfg.stall_eps
                   and len(self.graph.supports()) == n_support_before)
        self.no_progress_steps = self.no_progress_steps + 1 if stalled else 0

        # 终止条件二：预算终止
        self.done = (self.tool_call_count >= self.cfg.max_steps
                     or self.no_progress_steps >= self.cfg.k_stall)
        reward = self._compute_reward(k_delta)
        return self._get_state(), reward, self.done

    def _compute_reward(self, k_min_delta: float) -> float:
        w = self.cfg.reward_weights
        r_final = 1.0 if self.ground_truth_correct else 0.0
        r_robust = k_min_delta
        r_efficiency = -0.1 * self.tool_call_count
        return w["final"] * r_final + w["robust"] * r_robust + w["efficiency"] * r_efficiency
