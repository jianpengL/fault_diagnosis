"""轨迹采样：对每条训练样本采样多条轨迹。

对应开题报告 §4.5.3。每样本 8 条轨迹，总 3200 条。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from src.rl.policy import PolicyNetwork


@dataclass
class Trajectory:
    states: list[list[float]]
    actions: list[int]
    log_probs: list[torch.Tensor]
    rewards: list[float]
    total_reward: float
    final_k_min: float
    old_log_probs: list[torch.Tensor] = None  # 采样时 policy 的 log_prob（detach）
    n_actions: int = 0                        # 每步候选动作数 = 工具数 + 1（logits 截断用）

    def __post_init__(self):
        if self.old_log_probs is None:
            self.old_log_probs = [lp.detach() for lp in self.log_probs]


def sample_trajectory(policy: PolicyNetwork,
                      env,
                      evidence_adder: Callable[[str], list],
                      deterministic: bool = False) -> Trajectory:
    """采样一条轨迹。"""
    state = env.reset()
    states, actions, log_probs, rewards = [], [], [], []
    n_actions = len(env.filtered_tools) + 1  # 含终止动作 a_stop
    while not env.done:
        action, log_prob = policy.act(state, n_actions, deterministic)
        next_state, reward, done = env.step(action, evidence_adder)
        states.append(state)
        actions.append(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        state = next_state
        if done:
            break
    final_k = env.prev_k_min
    return Trajectory(
        states=states, actions=actions, log_probs=log_probs,
        rewards=rewards, total_reward=sum(rewards), final_k_min=final_k,
        n_actions=n_actions,
    )


def sample_group(policy: PolicyNetwork, env, evidence_adder,
                 n_trajectories: int = 8) -> list[Trajectory]:
    """对同一 env 采样一组轨迹（GRPO 用组内归一化）。"""
    return [sample_trajectory(policy, env, evidence_adder)
            for _ in range(n_trajectories)]
