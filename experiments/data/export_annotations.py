"""导出粗标注预标文件 ``data/annotations/coarse_annotations.json``。

预标字段（root_cause_correct / sufficiency_level / is_hallucination）来自
preprocess 样本池的规则判定，人工只需抽检修正 ≥20% 并补充关键证据行号。

同时按故障类型分层固定三个子集（seed 固定，可复现）：

- ``param_optimization``：每数据集前 ``--n-opt`` 条（默认 800），贝叶斯参数优化用；
- ``validation``：每数据集随后 ``--n-val`` 条（默认 200），参数优化验证用；
- ``fine_annotation``：全池分层抽 ``--n-fine`` 条（默认 200），精标注（边关系真值）用。

文件内记录顺序为：各数据集优化集 → 各数据集验证集 → 其余，
因此 ``coarse[:2*n_opt]`` 恰为优化集、``coarse[2*n_opt:2*(n_opt+n_val)]`` 为验证集。

用法::

    python -m experiments.data.export_annotations
    python -m experiments.data.export_annotations --datasets hdfs --out data/samples/_ann_demo.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

from config.settings import settings
from experiments.data.dataset import FaultSample, load_processed_samples, stratified_sample


def _key_evidence(sample: FaultSample) -> list[str]:
    """取「直接症状/致病因素」且 supports/contradicts 的证据内容，供标注人定位。"""
    out = []
    for spec in sample.evidence_specs:
        try:
            role, content, relation = spec[1], spec[2], spec[3]
        except (IndexError, TypeError):
            continue
        if role in ("直接症状", "致病因素") and relation in ("supports", "contradicts"):
            out.append(content)
    return out


def _record(sample: FaultSample, opt_ids: set[str], val_ids: set[str],
            fine_ids: set[str]) -> dict:
    return {
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "fault_type": sample.fault_type,
        "fault_description": sample.fault_description,
        "root_cause": sample.root_cause,
        # 规则预标（人工抽检修正的对象）
        "root_cause_correct": sample.root_cause_correct,
        "sufficiency_level": sample.sufficiency_level,
        "is_hallucination": sample.is_hallucination,
        "key_evidence": _key_evidence(sample),
        "key_evidence_lines": [],  # 人工填写：ground truth 关键日志行号
        "subsets": {
            "param_optimization": sample.sample_id in opt_ids,
            "validation": sample.sample_id in val_ids,
            "fine_annotation": sample.sample_id in fine_ids,
        },
        "human_review": {
            "reviewed": False,
            "root_cause_correct": None,
            "sufficiency_level": None,
            "is_hallucination": None,
            "reviewer": "",
            "notes": "",
        },
    }


def export_annotations(datasets: list[str], n_opt: int, n_val: int, n_fine: int,
                       out_path) -> dict:
    pools = {ds: load_processed_samples(ds) for ds in datasets}
    for ds, pool in pools.items():
        if not pool:
            raise SystemExit(f"[error] {ds} 样本池为空，先跑 "
                             f"`python -m experiments.data.preprocess --dataset {ds}`")

    # 精标注子集：全池分层抽 n_fine（seed 与 opt/val 不同，避免与业务无关的耦合）
    fine_ids = {s.sample_id for s in stratified_sample(
        [s for pool in pools.values() for s in pool], n=n_fine, seed=1337)}

    opt_records: list[dict] = []
    val_records: list[dict] = []
    rest_records: list[dict] = []
    opt_ids_all: set[str] = set()
    val_ids_all: set[str] = set()
    for ds in datasets:
        pool = pools[ds]
        picked = stratified_sample(pool, n=n_opt + n_val, seed=42)
        opt_ids = {s.sample_id for s in picked[:n_opt]}
        val_ids = {s.sample_id for s in picked[n_opt:]}
        opt_ids_all |= opt_ids
        val_ids_all |= val_ids
        opt_records.extend(_record(s, opt_ids, val_ids, fine_ids) for s in picked[:n_opt])
        for s in pool:
            if s.sample_id in opt_ids:
                continue
            rec = _record(s, opt_ids, val_ids, fine_ids)
            (val_records if s.sample_id in val_ids else rest_records).append(rec)

    # 优化集在前、验证集次之、剩余在后
    records = opt_records + val_records + rest_records

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": datasets,
        "total": len(records),
        "per_dataset": {ds: len(pools[ds]) for ds in datasets},
        "subsets": {
            "param_optimization": len(opt_ids_all),
            "validation": len(val_ids_all),
            "fine_annotation": len(fine_ids),
        },
        "level_dist": dict(sorted(Counter(str(r["sufficiency_level"]) for r in records).items())),
        "fault_type_dist": dict(sorted(Counter(r["fault_type"] for r in records).items())),
        "seed": {"opt_val": 42, "fine": 1337},
    }
    meta_path = out_path.with_name(out_path.stem + ".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"已导出 {len(records)} 条粗标注 → {out_path}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="导出粗标注预标文件")
    ap.add_argument("--datasets", default="bgl,hdfs", help="逗号分隔：bgl,hdfs")
    ap.add_argument("--n-opt", type=int, default=800, help="每数据集参数优化子集条数")
    ap.add_argument("--n-val", type=int, default=200, help="每数据集参数验证子集条数")
    ap.add_argument("--n-fine", type=int, default=200, help="全池精标注子集条数")
    ap.add_argument("--out", default=None,
                    help="输出 JSON（默认 data/annotations/coarse_annotations.json）")
    args = ap.parse_args()
    out = (settings.paths.annotations_dir / "coarse_annotations.json"
           if args.out is None else settings.paths.data_dir / args.out)
    export_annotations(args.datasets.split(","), args.n_opt, args.n_val,
                       args.n_fine, out)


if __name__ == "__main__":
    main()
