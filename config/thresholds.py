"""VRC / GNN / 参数空间 / RL 阈值与超参数定义。

对应开题报告附录A。所有数值常量集中在此，便于复现与敏感性分析。
"""
from __future__ import annotations

import json
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# I2-B: 可学习参数空间（贝叶斯优化搜索范围）
# 约束：alpha + beta + gamma + delta = 1（优化时投影归一化）
# ============================================================
PARAM_SPACE = {
    "alpha": (0.1, 0.5),       # 来源可靠性权重
    "beta": (0.05, 0.3),       # 时间相关性权重
    "gamma": (0.1, 0.4),       # 语义相关性权重
    "delta": (0.05, 0.3),      # 特异性权重
    "lambda": (1.0, 3.0),      # 矛盾惩罚系数
    "tau": (0.3, 0.7),         # 充分性阈值
    "theta_conf": (0.3, 0.9),  # 认证置信度阈值
}

# 人工设定的默认参数（作为 baseline B4/B5 使用）
DEFAULT_PARAMS = {
    "alpha": 0.35, "beta": 0.20, "gamma": 0.25, "delta": 0.20,
    "lambda": 2.0, "tau": 0.5, "theta_conf": 0.5,
}


def calibrated_params(path: str | Path | None = None) -> dict[str, float]:
    """加载 T6 在真实样本池上标定出的 VRC 参数。

    产物由 ``experiments.t6_threshold_calibration`` 写入
    ``outputs/models/vrc_calibrated_params.json``；文件缺失或损坏时回退到
    ``DEFAULT_PARAMS``（保证任意环境都能跑通）。

    .. note::
        默认参数 ``tau=0.5`` 会让「零支持证据」的对照样本恰好过线
        （σ(0)=0.5），真实数据上必须使用标定后的参数，否则判决指标无意义。
    """
    p = Path(path) if path else _PROJECT_ROOT / "outputs" / "models" / "vrc_calibrated_params.json"
    params = dict(DEFAULT_PARAMS)
    if not p.exists():
        return params
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return params
    params.update({k: float(v) for k, v in data.get("params", {}).items()})
    return params

# ============================================================
# I2-A: GNN (GAT) 配置
# ============================================================
GNN_CONFIG = {
    "node_features": 128,
    "hidden": 64,
    "heads": 4,
    "loss": "focal_contrastive",     # Focal Loss + 对比学习辅助损失
    "focal_alpha": 0.35,             # 正类加权：错误边占 16%，0.35 提召回补 R 短板
    "focal_gamma": 2.0,
    "alpha_contrast": 0.1,           # 对比损失权重
    "optimizer": "AdamW",
    "lr": 5e-4,                      # 1e-3 对部分初始化发散（fold 崩 0 根因）
    "weight_decay": 5e-4,
    "epochs": 40,                    # 定稿：40 epoch（lr=5e-4 + cosine 调度 + focal α=0.35）
    "early_stopping_patience": 15,
    "dropout": 0.3,
    "theta_gnn": 0.5,                # 可疑边阈值
    "n_training_edges": 44983,       # 定稿：L1 203 边 + L2 44780 边（见 data/gnn_training/build_meta.json）
    "cv_folds": 5,
}

# ============================================================
# I1: VRC 配置
# ============================================================
VRC_CONFIG = {
    "K_MAX": 5,            # 最大翻转搜索深度
    "lambda_vrc": 1.5,     # 置信度敏感度
    "mu": 3.0,             # 期望最低鲁棒水平（拐点）
    "w_hyp_threshold": 0.3,  # 情景B假想权重阈值
}

# ============================================================
# RL (GRPO) 配置
# ============================================================
RL_CONFIG = {
    "algorithm": "GRPO",
    "policy_network": {"layers": [8, 128, 64], "activation": "ReLU"},
    "n_samples": 1600,
    "trajectories_per_sample": 8,
    "total_trajectories": 102400,
    "learning_rate": 1e-4,
    "epochs": 8,
    "clip_ratio": 0.2,
    "reward_weights": {"final": 0.5, "robust": 0.3, "efficiency": 0.2},
    # 终止条件（对应项目报告 §4.5.2）
    "max_steps": 8,          # 终止条件二：工具调用预算上限 T_max（默认工具集 4 个 × 2 轮，与 ReAct 基线一致）
    "k_stall": 3,            # 终止条件三：连续无进展步数阈值
    "stall_eps": 1e-3,       # 停滞判定：Δk_min ≤ stall_eps 且无新 supports 边视为无进展
}

# ============================================================
# 误差注入配置（GNN 训练数据扩充）
# ============================================================
INJECTION_CONFIG = {
    "fp_rate": 0.15,         # 假阳性注入率
    "fn_rate": 0.15,         # 假阴性注入率
    "fa_rate": 0.06,         # FA 硬负例图级注入率（借其他样本真 supports 边）
    "camouflage_rate": 0.85, # FP/FN 置信度协同伪装率（其余保留"粗心 LLM"痕迹）
}

# 故障关键词（节点内容统计特征用）
FAULT_KEYWORDS = [
    "ERROR", "WARN", "FATAL", "fatal", "error", "exception", "timeout",
    "failed", "failure", "crash", "leak", "deadlock", "overflow",
    "oom", "killed", "panic", "corrupt", "denied", "refused",
]
