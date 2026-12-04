"""GRPO 策略网络：轻量 MLP（3层，hidden=128）。

对应开题报告 §4.5.3。不微调 LLM，只训练策略网络 MLP。
输入 8 维状态 → 输出 n_tools+1 维 logits（最后一位为终止动作 a_stop）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config.thresholds import RL_CONFIG


class PolicyNetwork(nn.Module):
    """MLP 策略网络：[8, 128, 64, n_tools+1]（输出含终止动作 a_stop）。"""

    def __init__(self, state_dim: int = 8, hidden: int = 128,
                 hidden2: int = 64, n_tools: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden2)
        self.fc3 = nn.Linear(hidden2, n_tools)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # logits

    def act(self, state: list[float], n_actions: int,
            deterministic: bool = False) -> tuple[int, torch.Tensor]:
        """采样动作。n_actions = 工具数 + 1（终止动作 a_stop）。返回 (action_idx, log_prob)。"""
        if n_actions != self.fc3.out_features:
            # 动态适配候选动作数
            logits = self.forward(torch.tensor(state, dtype=torch.float32))[:n_actions]
        else:
            logits = self.forward(torch.tensor(state, dtype=torch.float32))
        if deterministic:
            action = int(logits.argmax().item())
        else:
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = int(dist.sample().item())
        log_prob = F.log_softmax(logits, dim=-1)[action]
        return action, log_prob


def build_policy(n_tools: int = 4) -> PolicyNetwork:
    """n_tools 为工具数；输出维度为 n_tools+1（额外一位为终止动作 a_stop）。"""
    return PolicyNetwork(n_tools=n_tools + 1)
