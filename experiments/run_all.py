"""实验总入口：python experiments/run_all.py --exp E1

支持 --exp E1..E9 / all。每个实验脚本独立可执行。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import time

from config.settings import settings


EXPERIMENTS = {
    "E1": "experiments.e1_hallucination:run_e1",
    "E2": "experiments.e2_threshold:run_e2",
    "E3": "experiments.e3_critical_edge:run_e3",
    "E4": "experiments.e4_gnn_detection:run_e4",
    "E5": "experiments.e5_gnn_vrc_joint:run_e5",
    "E6": "experiments.e6_param_optimization:run_e6",
    "E7": "experiments.e7_ablation:run_e7",
    "E8": "experiments.e8_comprehensive_rl:run_e8",
    "E9": "experiments.e9_cross_dataset:run_e9",
}


def _run_entry(entry: str):
    module, func = entry.split(":")
    mod = __import__(module, fromlist=[func])
    return getattr(mod, func)()


def main():
    parser = argparse.ArgumentParser(description="故障诊断因果鲁棒性实验运行器")
    parser.add_argument("--exp", default="all", help="E1..E9 或 all")
    parser.add_argument("--skip", default="", help="逗号分隔的跳过列表，如 E8")
    parser.add_argument("--out", default=None, help="结果汇总输出路径")
    args = parser.parse_args()

    settings.paths.ensure()
    selected = list(EXPERIMENTS.keys()) if args.exp.lower() == "all" else [args.exp.upper()]
    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}

    results = {}
    for exp in selected:
        if exp not in EXPERIMENTS:
            print(f"[skip] 未知实验 {exp}")
            continue
        if exp in skip:
            results[exp] = {"status": "skipped",
                            "note": "按 --skip 跳过（未在本轮运行）"}
            print(f"\n==== 跳过 {exp} ====")
            continue
        print(f"\n==== 运行 {exp} ====")
        t0 = time.time()
        try:
            res = _run_entry(EXPERIMENTS[exp])
            results[exp] = {"status": "ok", "elapsed_s": round(time.time() - t0, 2),
                            "summary": res}
            print(f"[done] {exp} 用时 {results[exp]['elapsed_s']}s")
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[exp] = {"status": "error", "error": str(e)}
            print(f"[fail] {exp}: {e}")

    import json
    out_path = args.out or str(settings.paths.results_dir / "run_all_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n汇总已保存到 {out_path}")


if __name__ == "__main__":
    main()
