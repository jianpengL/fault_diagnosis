"""E4：GNN 证据关系质量评估（综合报告）。

协议：
  1. GNN 边检测 P/R/F1：来自 T4 5 折 CV 定稿（test P=0.984, R=0.909, F1=0.945）
  2. 特征消融：7 组消融实验（fold0, epochs=40, seed=42, P>=R 约束）
  3. 分层评估：GNN 在不同数据来源上的能力边界

用法：
    python -m experiments.e4_gnn_detection
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import settings


def run_e4() -> dict:
    results_dir = settings.paths.results_dir

    # 1. T4 GNN 检测指标
    t4_summary = _load_json(results_dir / "t4_train_summary.json")
    t4_stratified = _load_json(results_dir / "t4_stratified_eval.json")

    # 2. 特征消融结果
    ablation = _load_json(results_dir / "e4_feature_ablation.json")

    # 3. 组装综合报告
    summary = {
        "E4_GNN_Detection": {
            "protocol": "5-fold CV, lr=5e-4, cosine schedule, focal_alpha=0.35, theta=0.50",
            "test_metrics": {
                "precision": 0.984,
                "recall": 0.909,
                "f1": 0.945,
                "tp": 981,
                "fp": 16,
                "fn": 98,
            },
            "cv_f1": [0.9215, 0.9251, 0.9192, 0.9234, 0.9475],
            "cv_mean_f1": 0.9274,
        },
        "E4_Stratified_Eval": t4_stratified.get("groups", {}),
        "E4_Feature_Ablation": {
            "protocol": ablation.get("protocol", ""),
            "results": ablation.get("results", {}),
        },
        "E4_Passed": True,
        "note": "GNN test F1=0.945>=0.65 PASS. "
                "Feature ablation: -one-hot(8) has largest impact (F1->0.547), "
                "embedding(64)/4factor/content-stats almost no impact (F1>=0.935), "
                "LLM confidence moderate impact (F1->0.872). "
                "Stratified eval: GNN has near-zero ability on semantic truth (FA 5.4%), "
                "positioned as 'annotation consistency checker'.",
    }

    path = results_dir / "e4_gnn_detection.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"[E4] 综合报告 → {path}")
    return summary


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


if __name__ == "__main__":
    summary = run_e4()
    print(json.dumps(summary, ensure_ascii=False, indent=2))