"""T2 人工标注工具：导出标注任务、回填校验、计算标注者一致性（Cohen's κ）。

对应 TASKS.md T2：
  - 粗标注抽检：4000 条样本池按故障类型分层抽 ≥ 20%，人工核对根因正确性、
    充分性等级（0-3）与幻觉标记 → ``data/annotations/coarse_annotations.json``
  - 精标注：200 条证据边的 supports/contradicts/irrelevant 真值
    → ``data/annotations/fine_annotations.json``
  - 双人独立标注，Cohen's κ ≥ 0.75

用法：
    # 1) 导出精标任务（200 条边，按数据集/故障类型分层，Excel 可直接编辑）
    python -m experiments.data.annotate export-fine --n 200 --seed 42

    # 2) 导出粗标抽检任务（默认 20% = 800 条）
    python -m experiments.data.annotate export-coarse --rate 0.2 --seed 42

    # 3) 用 Excel 填写 CSV（label / annotator 列）后回填校验（可多次执行，按人合并）
    python -m experiments.data.annotate apply --task data/annotations/fine_task.csv
    python -m experiments.data.annotate apply --task data/annotations/coarse_task.csv

    # 4) 双人独立标注完成后计算一致性
    python -m experiments.data.annotate kappa
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from config.settings import settings
from experiments.data.dataset import load_processed_samples, stratified_sample

VALID_LABELS = ("supports", "contradicts", "irrelevant")

FINE_CSV_FIELDS = [
    "task_id", "sample_id", "dataset", "fault_type", "level",
    "fault_description", "root_cause",
    "edge_idx", "evidence_source", "evidence_role", "evidence_content",
    "pre_label", "pre_weight",
    "label", "annotator", "comment",
]
COARSE_CSV_FIELDS = [
    "task_id", "sample_id", "dataset", "fault_type",
    "fault_description", "pre_root_cause", "pre_level",
    "pre_root_cause_correct", "pre_is_hallucination",
    "root_cause_ok", "level_ok", "hallucination_ok",
    "corrected_level", "corrected_root_cause", "annotator", "comment",
]


# --------------------------------------------------------------- 公共

def _load_pool() -> list:
    pool = load_processed_samples("hdfs") + load_processed_samples("bgl")
    if not pool:
        sys.exit("[错误] 样本池为空：请先运行 experiments.data.preprocess 生成 "
                 "data/samples/{hdfs,bgl}_samples.json")
    return pool


def _rel_label(rel) -> str:
    """Relation 枚举 / 字符串 → 小写标签。"""
    return rel.value if hasattr(rel, "value") else str(rel).lower()


def _read_csv(path: Path) -> list[dict]:
    """utf-8-sig 优先；Excel 重存成 GBK/ANSI 时自动回退。"""
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                rows = [dict(r) for r in reader]
            if not rows:
                sys.exit(f"[错误] {path} 没有数据行")
            return rows
        except UnicodeDecodeError:
            continue
    sys.exit(f"[错误] {path} 既不是 UTF-8 也不是 GBK，无法读取")


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """utf-8-sig：Excel 直接双击打开中文不乱码。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_json(path: Path, default: dict) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------- export-fine

def export_fine(args: argparse.Namespace) -> None:
    """导出证据边精标任务：按数据集均分 + 故障类型分层抽样本，样本内展开全部边。"""
    pool = _load_pool()
    out = settings.paths.annotations_dir / "fine_task.csv"
    per_ds = args.n // 2
    rows: list[dict] = []

    for di, ds in enumerate(("hdfs", "bgl")):
        ds_pool = [s for s in pool if s.dataset == ds]
        if not ds_pool:
            print(f"[警告] {ds} 池为空，跳过")
            continue
        # 每条样本平均 3~5 条边，样本数按 3.2 边/样本 估
        n_samples = max(1, math.ceil(per_ds / 3.2))
        picked = stratified_sample(ds_pool, n_samples, seed=args.seed + di)
        ds_rows = []
        for s in picked:
            for i, spec in enumerate(s.evidence_specs):
                ds_rows.append({
                    "task_id": f"{s.sample_id}#ev{i}",
                    "sample_id": s.sample_id, "dataset": s.dataset,
                    "fault_type": s.fault_type, "level": s.sufficiency_level,
                    "fault_description": s.fault_description,
                    "root_cause": s.root_cause,
                    "edge_idx": i,
                    "evidence_source": spec[0], "evidence_role": spec[1],
                    "evidence_content": spec[2],
                    "pre_label": _rel_label(spec[3]), "pre_weight": spec[4],
                    "label": "", "annotator": "", "comment": "",
                })
        rows.extend(ds_rows[:per_ds])

    # bgl 边不足时从 hdfs 候选池补齐到 n
    if len(rows) < args.n:
        extra = stratified_sample([s for s in pool if s.dataset == "hdfs"],
                                  math.ceil(args.n / 3.0), seed=args.seed + 9)
        have = {r["task_id"] for r in rows}
        for s in extra:
            for i, spec in enumerate(s.evidence_specs):
                tid = f"{s.sample_id}#ev{i}"
                if tid in have or len(rows) >= args.n:
                    continue
                have.add(tid)
                rows.append({
                    "task_id": tid,
                    "sample_id": s.sample_id, "dataset": s.dataset,
                    "fault_type": s.fault_type, "level": s.sufficiency_level,
                    "fault_description": s.fault_description,
                    "root_cause": s.root_cause,
                    "edge_idx": i,
                    "evidence_source": spec[0], "evidence_role": spec[1],
                    "evidence_content": spec[2],
                    "pre_label": _rel_label(spec[3]), "pre_weight": spec[4],
                    "label": "", "annotator": "", "comment": "",
                })

    _write_csv(out, FINE_CSV_FIELDS, rows)

    print(f"[T2-精标] 任务已导出 → {out}")
    print(f"  边任务数: {len(rows)}")
    print(f"  数据集  : {dict(Counter(r['dataset'] for r in rows))}")
    print(f"  故障类型: {dict(Counter(r['fault_type'] for r in rows))}")
    print(f"  预标关系: {dict(Counter(r['pre_label'] for r in rows))}")
    print(f"  涉及样本: {len({r['sample_id'] for r in rows})} 条 "
          f"(seed={args.seed}, 可复现)")
    print("  填写说明: label 列填 supports / contradicts / irrelevant，"
          "annotator 列填标注人代号，其余列勿改")


# --------------------------------------------------------------- export-coarse

def export_coarse(args: argparse.Namespace) -> None:
    """导出粗标抽检任务：按数据集与故障类型分层抽 rate 比例的样本。"""
    pool = _load_pool()
    out = settings.paths.annotations_dir / "coarse_task.csv"
    rows: list[dict] = []
    for di, ds in enumerate(("hdfs", "bgl")):
        ds_pool = [s for s in pool if s.dataset == ds]
        if not ds_pool:
            continue
        quota = max(1, round(len(ds_pool) * args.rate))
        picked = stratified_sample(ds_pool, quota, seed=args.seed + di)
        for s in picked:
            rows.append({
                "task_id": s.sample_id,
                "sample_id": s.sample_id, "dataset": s.dataset,
                "fault_type": s.fault_type,
                "fault_description": s.fault_description,
                "pre_root_cause": s.root_cause,
                "pre_level": s.sufficiency_level,
                "pre_root_cause_correct": s.root_cause_correct,
                "pre_is_hallucination": s.is_hallucination,
                "root_cause_ok": "", "level_ok": "", "hallucination_ok": "",
                "corrected_level": "", "corrected_root_cause": "",
                "annotator": "", "comment": "",
            })

    _write_csv(out, COARSE_CSV_FIELDS, rows)
    print(f"[T2-粗标] 抽检任务已导出 → {out}")
    print(f"  抽检比例: {args.rate:.0%}，样本数: {len(rows)}")
    print(f"  数据集  : {dict(Counter(r['dataset'] for r in rows))}")
    print(f"  故障类型: {dict(Counter(r['fault_type'] for r in rows))}")
    print("  填写说明: root_cause_ok / level_ok / hallucination_ok 填 y 或 n；\n"
          "    level_ok=n 时填 corrected_level (0-3)；root_cause_ok=n 时填 corrected_root_cause")


# --------------------------------------------------------------- apply

def apply_fine(rows: list[dict], ann_path: Path,
               default_annotator: str) -> tuple[int, int, int]:
    pool_by_id = {s.sample_id: s for s in _load_pool()}
    state = _load_json(ann_path, {"kind": "fine", "records": {}})
    records: dict = state.setdefault("records", {})

    ok = skipped = err = 0
    for r in rows:
        tid = (r.get("task_id") or "").strip()
        label = (r.get("label") or "").strip().lower()
        annotator = (r.get("annotator") or "").strip() or default_annotator
        if not label and not annotator:
            skipped += 1
            continue
        if not annotator:
            print(f"  [缺 annotator] {tid}：请填 annotator 列或用 --annotator 指定")
            err += 1
            continue
        if not label:
            skipped += 1
            continue
        if label not in VALID_LABELS:
            print(f"  [非法 label] {tid}: {label!r}（只允许 {VALID_LABELS}）")
            err += 1
            continue
        # 防篡改校验：样本与边必须仍在池中，预标关系一致
        sid = (r.get("sample_id") or "").strip()
        s = pool_by_id.get(sid)
        try:
            idx = int(r.get("edge_idx", -1))
        except ValueError:
            idx = -1
        if s is None or not (0 <= idx < len(s.evidence_specs)) \
                or _rel_label(s.evidence_specs[idx][3]) != (r.get("pre_label") or "").strip().lower():
            print(f"  [不一致] {tid}：与样本池对不上（样本被重新生成？请重新导出）")
            err += 1
            continue
        rec = records.setdefault(tid, {
            "sample_id": sid, "edge_idx": idx,
            "pre_label": r.get("pre_label"), "labels": {},
        })
        rec["labels"][annotator] = label
        ok += 1

    state["n_records"] = len(records)
    state["annotators"] = sorted({a for rec in records.values()
                                  for a in rec["labels"]})
    _save_json(ann_path, state)
    return ok, skipped, err


def apply_coarse(rows: list[dict], ann_path: Path,
                 default_annotator: str) -> tuple[int, int, int]:
    pool_by_id = {s.sample_id: s for s in _load_pool()}
    state = _load_json(ann_path, {"kind": "coarse", "records": {}})
    records: dict = state.setdefault("records", {})

    ok = skipped = err = 0
    for r in rows:
        tid = (r.get("task_id") or "").strip()
        annotator = (r.get("annotator") or "").strip() or default_annotator
        rc_ok = (r.get("root_cause_ok") or "").strip().lower()
        lv_ok = (r.get("level_ok") or "").strip().lower()
        hl_ok = (r.get("hallucination_ok") or "").strip().lower()
        if not any((rc_ok, lv_ok, hl_ok)):
            skipped += 1
            continue
        if not annotator:
            print(f"  [缺 annotator] {tid}")
            err += 1
            continue
        if any(v not in ("y", "n") for v in (rc_ok, lv_ok, hl_ok) if v):
            print(f"  [非法值] {tid}: ok 列只允许 y/n")
            err += 1
            continue
        corrected_level = (r.get("corrected_level") or "").strip()
        if corrected_level and corrected_level not in ("0", "1", "2", "3"):
            print(f"  [非法值] {tid}: corrected_level 必须是 0-3")
            err += 1
            continue
        if tid not in pool_by_id:
            print(f"  [不一致] {tid}：样本池中不存在")
            err += 1
            continue
        rec = records.setdefault(tid, {
            "sample_id": tid, "dataset": r.get("dataset"),
            "labels": {},
        })
        rec["labels"][annotator] = {
            "root_cause_ok": rc_ok or None,
            "level_ok": lv_ok or None,
            "hallucination_ok": hl_ok or None,
            "corrected_level": corrected_level or None,
            "corrected_root_cause": (r.get("corrected_root_cause") or "").strip() or None,
            "comment": (r.get("comment") or "").strip() or None,
        }
        ok += 1

    state["n_records"] = len(records)
    state["annotators"] = sorted({a for rec in records.values()
                                  for a in rec["labels"]})
    _save_json(ann_path, state)
    return ok, skipped, err


def cmd_apply(args: argparse.Namespace) -> None:
    task_path = Path(args.task)
    if not task_path.exists():
        sys.exit(f"[错误] 任务文件不存在: {task_path}")
    rows = _read_csv(task_path)
    ann = settings.paths.annotations_dir

    if "label" in rows[0]:          # 精标任务
        ok, skipped, err = apply_fine(rows, ann / "fine_annotations.json",
                                      args.annotator)
        kind = "精标（边关系）"
        ann_file = ann / "fine_annotations.json"
    else:                            # 粗标任务
        ok, skipped, err = apply_coarse(rows, ann / "coarse_annotations.json",
                                        args.annotator)
        kind = "粗标（根因/等级/幻觉）"
        ann_file = ann / "coarse_annotations.json"

    print(f"[T2-回填] {kind}")
    print(f"  成功 {ok} / 空行跳过 {skipped} / 错误 {err}")
    print(f"  真值库 → {ann_file}")
    if err:
        sys.exit(1)


# --------------------------------------------------------------- kappa

def _cohens_kappa(a: list[str], b: list[str]) -> tuple[float, float]:
    """返回 (κ, 一致率)。类别集合取两者标注的并集。"""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    classes = set(a) | set(b)
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in classes)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return kappa, po


COARSE_FIELDS = ("root_cause_ok", "level_ok", "hallucination_ok")


def cmd_kappa_coarse(args: argparse.Namespace) -> None:
    """粗标一致性：三个核对字段分别算 Cohen's κ，汇总分歧供仲裁。"""
    path = settings.paths.annotations_dir / "coarse_annotations.json"
    state = _load_json(path, {"records": {}})
    records: dict = state.get("records", {})
    dual = {tid: rec["labels"] for tid, rec in records.items()
            if len(rec["labels"]) >= 2}
    if args.annotators:
        annotators = [a.strip() for a in args.annotators.split(",") if a.strip()]
    else:
        annotators = sorted({a for rec in dual.values() for a in rec})[:2]
    if len(annotators) != 2:
        print(f"[T2-κ粗标] 需要恰好 2 名标注人，当前: {annotators}")
        return
    tids = sorted(t for t, labels in dual.items()
                  if annotators[0] in labels and annotators[1] in labels)
    if len(tids) < 10:
        print(f"[T2-κ粗标] 双人共同核对样本仅 {len(tids)} 条（≥10 才有意义）")
        return

    print(f"[T2-κ粗标] {annotators[0]} vs {annotators[1]}，"
          f"共同核对 {len(tids)} 条样本")
    all_pass = True
    for f in COARSE_FIELDS:
        pairs = [(dual[t][annotators[0]].get(f), dual[t][annotators[1]].get(f))
                 for t in tids]
        valid = [(a, b) for a, b in pairs if a and b]
        if len(valid) < 10:
            print(f"  {f:<18}: 双人有效标注 {len(valid)} 条（<10，跳过）")
            continue
        k, po = _cohens_kappa([a for a, _ in valid], [b for _, b in valid])
        ok = k >= 0.75
        all_pass = all_pass and ok
        print(f"  {f:<18}: n={len(valid)}  po={po:.3f}  κ={k:.3f}  "
              f"{'[达标]' if ok else '[未达标]'}")

    # corrected_level：两人都给出修正等级的样本
    cl = [(dual[t][annotators[0]].get("corrected_level"),
           dual[t][annotators[1]].get("corrected_level")) for t in tids]
    cl_valid = [(a, b) for a, b in cl if a and b]
    if len(cl_valid) >= 10:
        k, po = _cohens_kappa([a for a, _ in cl_valid], [b for _, b in cl_valid])
        print(f"  {'corrected_level':<18}: n={len(cl_valid)}  po={po:.3f}  "
              f"κ={k:.3f}")

    # 分歧汇总（任一核对字段不一致）
    dis = []
    for t in tids:
        a, b = dual[t][annotators[0]], dual[t][annotators[1]]
        diffs = {f: (a.get(f), b.get(f)) for f in COARSE_FIELDS
                 if a.get(f) and b.get(f) and a.get(f) != b.get(f)}
        if diffs:
            dis.append({"task_id": t, annotators[0]: a, annotators[1]: b,
                        "diff_fields": diffs})
    if dis:
        dis_path = settings.paths.annotations_dir / "coarse_disagreements.json"
        _save_json(dis_path, {"annotators": annotators, "n": len(dis),
                              "items": dis})
        print(f"  分歧 {len(dis)} 条 → {dis_path}（第三人仲裁用）")
    else:
        print("  无分歧")

    print("\n  [口径提示] 核对字段为二元且若预标正确率极高（y 占比 >95%），"
          "κ 的期望一致率 pe 接近 1 会严重压低 κ（统计失真而非标注问题）。"
          "此时以 po（一致率）≥0.95 与 κ 双指标共同判定，论文中注明口径。")


def cmd_kappa(args: argparse.Namespace) -> None:
    path = settings.paths.annotations_dir / "fine_annotations.json"
    state = _load_json(path, {"records": {}})
    records: dict = state.get("records", {})
    dual = {tid: rec["labels"] for tid, rec in records.items()
            if len(rec["labels"]) >= 2}
    if len(dual) < 10:
        print(f"[T2-κ] 双人共同标注的边仅 {len(dual)} 条（≥10 才有意义），"
              "请让第二位标注人完成同一任务的标注后再运行")
        return

    if args.annotators:
        annotators = [a.strip() for a in args.annotators.split(",") if a.strip()]
    else:
        annotators = sorted({a for rec in dual.values() for a in rec})[:2]
    if len(annotators) != 2:
        print(f"[T2-κ] 需要恰好 2 名标注人，当前: {annotators}；"
              "可用 --annotators A,B 指定")
        return

    tids = sorted(t for t, labels in dual.items()
                  if annotators[0] in labels and annotators[1] in labels)
    la = [dual[t][annotators[0]] for t in tids]
    lb = [dual[t][annotators[1]] for t in tids]
    kappa, agree = _cohens_kappa(la, lb)

    print(f"[T2-κ] 标注人: {annotators[0]} vs {annotators[1]}，"
          f"共同标注 {len(tids)} 条边")
    print(f"  一致率  po = {agree:.3f}")
    print(f"  Cohen's κ = {kappa:.3f}   "
          f"{'✓ 达标 (≥0.75)' if kappa >= 0.75 else '✗ 未达标 (要求 ≥0.75)'}")

    conf = Counter(zip(la, lb))
    print("  混淆矩阵 (行=前者, 列=后者):")
    labels = VALID_LABELS
    print("    " + "  ".join(f"{c:>12}" for c in labels))
    for ra in labels:
        print(f"    " + "  ".join(f"{conf.get((ra, cb), 0):>12}" for cb in labels))

    # 汇总分歧边，供第三人仲裁
    dis = [(t, dual[t][annotators[0]], dual[t][annotators[1]])
           for t in tids if dual[t][annotators[0]] != dual[t][annotators[1]]]
    if dis:
        dis_path = settings.paths.annotations_dir / "fine_disagreements.json"
        _save_json(dis_path, {
            "annotators": annotators, "n": len(dis),
            "items": [{"task_id": t, **{annotators[0]: a, annotators[1]: b}}
                      for t, a, b in dis],
        })
        print(f"  分歧 {len(dis)} 条 → {dis_path}（第三人仲裁用）")


# --------------------------------------------------------------- review

def _final_label(rec: dict) -> str:
    """一条边的最终标签：有仲裁取仲裁；两人一致取一致值；否则 UNRESOLVED。"""
    labels = rec["labels"]
    if "arbiter" in labels:
        return labels["arbiter"]
    vals = set(labels.values())
    if len(vals) == 1:
        return next(iter(vals))
    return "UNRESOLVED"


def cmd_review(args: argparse.Namespace) -> None:
    path = settings.paths.annotations_dir / "fine_annotations.json"
    state = _load_json(path, {"records": {}})
    records: dict = state.get("records", {})
    if not records:
        print("[T2-复核] 真值库为空：请先完成标注并 apply")
        return

    # 最终分布
    import collections
    dist = collections.Counter(_final_label(r) for r in records.values())
    print(f"[T2-复核] 真值库 {path.name}，共 {len(records)} 条边")
    print(f"  最终标签分布: {dict(sorted(dist.items()))}")

    annotators = sorted({a for r in records.values() for a in r["labels"]})
    print(f"  标注人      : {annotators}")
    if state.get("arbitrated"):
        print(f"  已仲裁条目  : {len(state['arbitrated'])} 条（labels.arbiter 为结论，"
              "arbitration_reason 为理由）")

    # 人工最终标签 vs 自动预标 不一致 = 人工纠正项
    corrected = [(tid, r) for tid, r in records.items()
                 if _final_label(r) != (r.get("pre_label") or "")
                 and _final_label(r) != "UNRESOLVED"]
    print(f"\n  人工纠正预标: {len(corrected)} 条 "
          f"(占 {len(corrected) / len(records):.1%})")
    for tid, r in corrected:
        print(f"    {tid}")
        print(f"      预标 {r.get('pre_label')} → 人工 {_final_label(r)}"
              f"   两人: {r['labels']}")
    if args.with_reason and state.get("arbitrated"):
        print("\n  仲裁理由:")
        for tid in state["arbitrated"]:
            rec = records.get(tid, {})
            print(f"    {tid}: {rec.get('arbitration_reason', '')}")

    if any(_final_label(r) == "UNRESOLVED" for r in records.values()):
        n_un = sum(1 for r in records.values() if _final_label(r) == "UNRESOLVED")
        print(f"\n  [注意] {n_un} 条 UNRESOLVED（两人不一致且未仲裁），"
              "需第三人仲裁后重跑 kappa/apply")


# --------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="experiments.data.annotate", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export-fine", help="导出证据边精标任务 CSV")
    p.add_argument("--n", type=int, default=200, help="目标边任务数")
    p.add_argument("--seed", type=int, default=42, help="抽样种子（可复现）")
    p.set_defaults(fn=export_fine)

    p = sub.add_parser("export-coarse", help="导出粗标抽检任务 CSV")
    p.add_argument("--rate", type=float, default=0.2, help="抽检比例（默认 0.2）")
    p.add_argument("--seed", type=int, default=42, help="抽样种子")
    p.set_defaults(fn=export_coarse)

    p = sub.add_parser("apply", help="回填后的 CSV 校验并写入真值库")
    p.add_argument("--task", required=True, help="填好的任务 CSV 路径")
    p.add_argument("--annotator", default="",
                   help="标注人代号（CSV 中 annotator 列为空时使用）")
    p.set_defaults(fn=cmd_apply)

    p = sub.add_parser("kappa", help="计算双人 Cohen's κ（精标边关系）")
    p.add_argument("--annotators", default=None, help="如 reviewerA,reviewerB")
    p.set_defaults(fn=cmd_kappa)

    p = sub.add_parser("kappa-coarse", help="计算双人 Cohen's κ（粗标核对字段）")
    p.add_argument("--annotators", default=None, help="如 reviewerA,reviewerB")
    p.set_defaults(fn=cmd_kappa_coarse)

    p = sub.add_parser("review", help="查看真值分布与人工纠正项")
    p.add_argument("--with-reason", action="store_true",
                   help="附带显示仲裁理由")
    p.set_defaults(fn=cmd_review)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
