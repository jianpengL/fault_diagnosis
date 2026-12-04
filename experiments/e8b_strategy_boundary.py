"""E8b: strategy boundary evaluation (random / reversed / fixed / rl).

k_min = VRC verdict robustness rounds (higher is better), inf clamped to
6.0 as in E8. Reuses E8 environment and data split; does not modify e8.
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

from experiments.e1_hallucination import _experiment_params
from experiments.e8_comprehensive_rl import (
    _make_adder, _make_env, _rollout, _stratified)
from experiments.data.dataset import load_processed_samples
from src.rl.train import load_policy


def _rollout_generic(sample, params, chooser) -> dict:
    env = _make_env(sample, params)
    adder = _make_adder(sample, params, env)
    state = env.reset()
    steps = 0
    while not env.done:
        action = chooser(steps, len(env.filtered_tools)) % len(env.filtered_tools)
        state, _, done = env.step(action, adder)
        steps += 1
        if done:
            break
    k = env.prev_k_min
    return {"k_min": k if k != float("inf") else 6.0, "steps": steps}

def run_e8b(seed: int = 42, n_eval: int = 200) -> dict:
    params = _experiment_params()
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    samples = _stratified(pool, 800, seed)
    # E8 实际运行参数（e8_comprehensive_rl.json: n_train_samples=120）
    rl_train = _stratified([s for s in pool if s not in samples], 120, seed + 1)
    used_ids = {s.sample_id for s in samples} | {s.sample_id for s in rl_train}
    eval_pool = [s for s in pool if s.sample_id not in used_ids]
    eval_samples = _stratified(eval_pool, n_eval, seed + 2)
    print(f"[E8b] eval samples: {len(eval_samples)}")

    rl_policy = load_policy(n_tools=4)
    rng = random.Random(seed)

    def choose_random(steps, n):
        return rng.randrange(n)

    def choose_reversed(steps, n):
        return (n - 1) - steps % n

    strategies = {
        "random": [_rollout_generic(s, params, choose_random) for s in eval_samples],
        "reversed": [_rollout_generic(s, params, choose_reversed) for s in eval_samples],
        "fixed": [_rollout(None, s, params, mode="fixed") for s in eval_samples],
        "rl": [_rollout(rl_policy, s, params, mode="rl") for s in eval_samples],
    }

    out = {"n_eval": len(eval_samples), "seed": seed, "strategies": {}}
    for name, rs in strategies.items():
        ks = [r["k_min"] for r in rs]
        out["strategies"][name] = {
            "k_min_mean": round(statistics.mean(ks), 4),
            "k_min_median": round(statistics.median(ks), 4),
            "steps_mean": round(statistics.mean(r["steps"] for r in rs), 4),
        }
        s = out["strategies"][name]
        print(f"[E8b] {name:<9} k_min mean={s['k_min_mean']:.4f} "
              f"median={s['k_min_median']:.4f} steps={s['steps_mean']:.2f}")

    try:
        from scipy.stats import mannwhitneyu
        for base in ("random", "reversed", "fixed"):
            u, p = mannwhitneyu([r["k_min"] for r in strategies["rl"]],
                                [r["k_min"] for r in strategies[base]],
                                alternative="greater")
            out["strategies"][f"rl_vs_{base}"] = {
                "U": round(float(u), 1), "p_one_sided": round(float(p), 5)}
            print(f"[E8b] rl vs {base}: U={u:.1f} p(one-sided)={p:.5f}")
    except Exception as e:
        print(f"[E8b] Mann-Whitney skipped: {e}")

    path = Path("outputs/results/e8b_strategy_boundary.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"[E8b] saved -> {path}")
    return out


if __name__ == "__main__":
    run_e8b()