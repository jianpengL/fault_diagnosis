"""GRPO 训练脚本（3200 条轨迹）。

对应开题报告 §4.5.3。无 critic 网络，用组内奖励归一化估计优势。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from config.settings import settings
from config.thresholds import RL_CONFIG
from src.rl.policy import build_policy
from src.rl.rollout import sample_group, Trajectory


def grpo_update(policy, group: list[Trajectory], optimizer,
                clip_ratio: float = 0.2) -> float:
    """单组 GRPO 更新（标准实现：重算当前策略 log_prob，ratio = exp(new − old)）。

    优势 A_i = (R_i − mean(R)) / (std(R) + eps)，组内归一化。
    损失 = −mean(min(ratio·A, clip(ratio)·A))。
    """
    import torch.nn.functional as F

    rewards = np.array([t.total_reward for t in group])
    mean_r = rewards.mean()
    std_r = rewards.std() + 1e-8
    advantages = (rewards - mean_r) / std_r

    total_loss = 0.0
    n_steps = 0
    for traj, adv in zip(group, advantages):
        n_actions = traj.n_actions or policy.fc3.out_features
        for state, action, old_lp in zip(traj.states, traj.actions,
                                         traj.old_log_probs):
            logits = policy.forward(torch.tensor(state, dtype=torch.float32))
            if n_actions != policy.fc3.out_features:
                logits = logits[:n_actions]
            new_lp = F.log_softmax(logits, dim=-1)[action]
            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * adv
            total_loss = total_loss - torch.min(surr1, surr2)
            n_steps += 1
    loss = total_loss / max(n_steps, 1)
    optimizer.zero_grad()
    if loss.requires_grad:
        loss.backward()
        optimizer.step()
    return float(loss.item()) if hasattr(loss, "item") else float(loss)


def train_grpo(env_factory: Callable[[], object],
               evidence_adder_factory: Callable[[], Callable],
               n_samples: int = RL_CONFIG["n_samples"],
               trajectories_per_sample: int = RL_CONFIG["trajectories_per_sample"],
               epochs: int = RL_CONFIG["epochs"],
               lr: float = RL_CONFIG["learning_rate"],
               n_tools: int = 4,
               save: bool = True) -> dict:
    """GRPO 训练主循环。

    env_factory: 无参，返回新 RLEnv
    evidence_adder_factory: 无参，返回 evidence_adder 函数
    """
    policy = build_policy(n_tools=n_tools)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    history = {"epoch_loss": [], "mean_reward": []}
    for epoch in range(epochs):
        epoch_loss = 0.0
        all_rewards = []
        for _ in range(n_samples):
            env = env_factory()
            adder = evidence_adder_factory()
            group = sample_group(policy, env, adder, trajectories_per_sample)
            loss = grpo_update(policy, group, optimizer, RL_CONFIG["clip_ratio"])
            epoch_loss += loss
            all_rewards.extend([t.total_reward for t in group])
        history["epoch_loss"].append(epoch_loss / n_samples)
        history["mean_reward"].append(float(np.mean(all_rewards)))

    if save:
        settings.paths.ensure()
        path = settings.paths.models_dir / "rl_policy.pt"
        torch.save(policy.state_dict(), path)
        with open(settings.paths.models_dir / "rl_train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_traj = n_samples * trajectories_per_sample * epochs
    return {"total_trajectories": total_traj, "history": history,
            "final_mean_reward": history["mean_reward"][-1] if history["mean_reward"] else 0.0}


def load_policy(path: Optional[Path] = None, n_tools: int = 4) -> PolicyNetwork:
    policy = build_policy(n_tools=n_tools)
    if path is None:
        path = settings.paths.models_dir / "rl_policy.pt"
    if path.exists():
        policy.load_state_dict(torch.load(path, map_location="cpu"))
    policy.eval()
    return policy
