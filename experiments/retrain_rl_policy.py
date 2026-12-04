"""重训 GRPO 策略（独立于 E8 全量实验）。

背景：终止条件定义落地后，策略网络动作空间从 n_tools 扩为
n_tools+1（新增终止动作 a_stop，见 src/rl/env.py / src/rl/policy.py），
旧 rl_policy.pt（4 输出头）与新网络不兼容，需重训。

训练口径与 E8 第 2 部分一致：真实样本 env（max_steps=3 预算）+
真实证据 adder，GRPO 标准 ratio 更新。

用法：
    python -m experiments.retrain_rl_policy                 # 全量（默认 1600×8×8）
    python -m experiments.retrain_rl_policy --samples 300 --epochs 2   # 快速
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import random
import time

import torch

from config.settings import settings
from config.thresholds import RL_CONFIG
from experiments.data.dataset import load_processed_samples
from experiments.e1_hallucination import _experiment_params
from experiments.e8_comprehensive_rl import TOOL_ORDER, _make_adder, _make_env
from src.rl.policy import build_policy
from src.rl.rollout import sample_group
from src.rl.train import grpo_update


def main(n_train: int, epochs: int, seed: int, out_name: str) -> dict:
    params = _experiment_params()
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    if not pool:
        raise SystemExit("[Retrain] 样本池为空，请先运行 experiments.data.preprocess")
    rng = random.Random(seed)
    train_samples = rng.sample(pool, min(n_train, len(pool)))
    print(f"[Retrain] GRPO 训练：{len(train_samples)} 样本 × "
          f"{RL_CONFIG['trajectories_per_sample']} 轨迹 × {epochs} epochs "
          f"(动作空间 = 4 工具 + a_stop)", flush=True)

    policy = build_policy(n_tools=len(TOOL_ORDER))
    optimizer = torch.optim.Adam(policy.parameters(), lr=RL_CONFIG["learning_rate"])
    current = {"sample": None}
    history = {"epoch_loss": [], "mean_reward": []}
    t0 = time.time()
    for ep in range(epochs):
        ep_loss, rewards = 0.0, []
        for _ in range(len(train_samples)):
            current["sample"] = train_samples[rng.randrange(len(train_samples))]
            env = _make_env(current["sample"], params)
            adder = _make_adder(current["sample"], params, env)
            group = sample_group(policy, env, adder,
                                 RL_CONFIG["trajectories_per_sample"])
            loss = grpo_update(policy, group, optimizer, RL_CONFIG["clip_ratio"])
            ep_loss += loss
            rewards.extend([t.total_reward for t in group])
        history["epoch_loss"].append(round(ep_loss / len(train_samples), 4))
        history["mean_reward"].append(round(float(sum(rewards) / len(rewards)), 4))
        print(f"[Retrain] epoch {ep + 1}/{epochs}  "
              f"loss={history['epoch_loss'][-1]:.4f}  "
              f"reward={history['mean_reward'][-1]:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    settings.paths.ensure()
    out_path = settings.paths.models_dir / out_name
    torch.save(policy.state_dict(), out_path)
    hist_path = settings.paths.models_dir / "rl_train_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"history": history, "n_train_samples": len(train_samples),
                   "epochs": epochs,
                   "total_trajectories": len(train_samples)
                   * RL_CONFIG["trajectories_per_sample"] * epochs,
                   "action_space": "n_tools + 1 (含终止动作 a_stop)",
                   "note": f"终止条件变更后重训：{len(train_samples)} 样本 × "
                           f"{RL_CONFIG['trajectories_per_sample']} 轨迹/样本 × "
                           f"{epochs} epochs"}, f, ensure_ascii=False, indent=2)
    result = {"epochs": epochs, "n_train_samples": len(train_samples),
              "mean_reward_first": history["mean_reward"][0],
              "mean_reward_last": history["mean_reward"][-1],
              "reward_gain": round(history["mean_reward"][-1]
                                   - history["mean_reward"][0], 4),
              "saved": str(out_path), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[Retrain] 完成：{result}", flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1600)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="rl_policy.pt")
    args = ap.parse_args()
    main(args.samples, args.epochs, args.seed, args.out)
