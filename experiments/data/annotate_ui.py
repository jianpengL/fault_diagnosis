"""T2 交互式精标工具：终端逐条显示样本上下文与证据，按 1/2/3 标注。

配合 ``experiments.data.annotate`` 使用：
    # 1) 交互标注（进度实时保存，可随时 Ctrl+C / q 退出，下次继续）
    python -m experiments.data.annotate_ui --annotator reviewerA

    # 2) 导出成 apply 可用的 CSV
    python -m experiments.data.annotate_ui --annotator reviewerA --export

    # 3) 回填真值库
    python -m experiments.data.annotate apply --task data/annotations/fine_task_reviewerA.csv

标注规则：
    [1] supports     证据内容能直接佐证根因描述的故障；频率统计的对象正是
                     根因对应的异常模板/告警类型时也算（弱支持）
    [2] contradicts  证据内容与根因描述矛盾（如根因说磁盘满，证据是网络超时）
    [3] irrelevant   与根因无关的常规日志 / 与根因无关的统计 / 通用知识
其余按键：s 跳过该条（稍后标）/ u 撤销上一条 / q 保存退出。
默认盲标（不显示自动预标），--show-pre 可查看预标对照。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path

from config.settings import settings

PROMPT = "\n  → 标注 [1]支持 [2]矛盾 [3]无关 [s]跳过 [u]撤销 [q]保存退出: "

KEYMAP = {"1": "supports", "2": "contradicts", "3": "irrelevant"}


def _progress_path(annotator: str, kind: str = "fine") -> Path:
    suffix = "" if kind == "fine" else f"_{kind}"
    return settings.paths.annotations_dir / f"ui_progress_{annotator}{suffix}.json"


def _load_progress(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"labels": {}, "skipped": []}


def _save_progress(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def _read_task_csv(task_path: Path) -> tuple[list[str], list[dict]]:
    """读任务 CSV，utf-8-sig 优先，Excel 重存成 GBK/ANSI 时自动回退。"""
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(task_path, encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                return list(reader.fieldnames or []), [dict(r) for r in reader]
        except UnicodeDecodeError:
            continue
    sys.exit(f"[错误] {task_path} 既不是 UTF-8 也不是 GBK，无法读取\n"
             "  若刚用 Excel 保存过：请先关闭 Excel，再重跑本命令")


def run(args: argparse.Namespace) -> None:
    task_path = Path(args.task) if args.task else \
        settings.paths.annotations_dir / "fine_task.csv"
    if not task_path.exists():
        sys.exit(f"[错误] 任务文件不存在: {task_path}")
    fields, rows = _read_task_csv(task_path)
    if not rows:
        sys.exit("[错误] 任务文件为空")

    prog_path = _progress_path(args.annotator)
    state = _load_progress(prog_path)
    labels: dict = state["labels"]          # task_id -> label
    history: list[str] = []

    # 按样本分组（同一故障的多条证据放在一起显示上下文）
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in rows:
        groups.setdefault(r["sample_id"], []).append(r)
    order = list(groups)

    todo = [sid for sid in order
            if any(r["task_id"] not in labels for r in groups[sid])]
    done_n = sum(1 for r in rows if r["task_id"] in labels)
    print(f"[T2-精标 UI] 标注人: {args.annotator} | 任务 {len(rows)} 条边 / "
          f"{len(groups)} 个样本 | 已完成 {done_n}，待标 {len(todo)} 个样本")
    print("  规则: [1]支持 [2]矛盾 [3]无关")
    print("   - 支持: 证据直接佐证根因，或频率统计的对象正是根因对应的")
    print("           异常模板/告警类型（弱支持也算支持，如『该模板出现 4 次』）")
    print("   - 无关: INFO 流水账、统计对象与根因无关、通用知识（『常见诱因，")
    print("           非本案例直接证据』这类几乎总是无关）")
    print()

    for gi, sid in enumerate(order):
        srows = groups[sid]
        if all(r["task_id"] in labels for r in srows):
            continue
        first = srows[0]
        print("=" * 78)
        print(f"样本 {gi + 1}/{len(order)}  {sid}  "
              f"({first['dataset']} / {first['fault_type']} / level {first['level']})")
        print(f"  故障描述: {first['fault_description']}")
        print(f"  根因    : {first['root_cause']}")
        print("-" * 78)

        for r in srows:
            tid = r["task_id"]
            if tid in labels:
                print(f"  证据 {r['edge_idx']}  [已标 {labels[tid]}] 跳过")
                continue
            print(f"  证据 #{r['edge_idx']}  (来源={r['evidence_source']}, "
                  f"角色={r['evidence_role']}, 自动权重={r['pre_weight']})")
            print(f"    内容: {r['evidence_content']}")
            if args.show_pre:
                print(f"    [预标对照: {r['pre_label']}]")
            while True:
                choice = _ask(PROMPT)
                if choice in KEYMAP:
                    labels[tid] = KEYMAP[choice]
                    history.append(tid)
                    state["labels"] = labels
                    _save_progress(prog_path, state)
                    break
                if choice == "s":
                    print("    (跳过，之后可再标)")
                    break
                if choice == "u":
                    if history:
                        last = history.pop()
                        labels.pop(last, None)
                        state["labels"] = labels
                        _save_progress(prog_path, state)
                        print(f"    已撤销 {last}")
                        # 回退到该证据重标：简单实现——提示重跑
                        break
                    print("    没有可撤销的标注")
                    continue
                if choice == "q":
                    _save_progress(prog_path, state)
                    print(f"\n[进度已保存] {prog_path}；"
                          f"已完成 {len(labels)}/{len(rows)}，"
                          "下次运行自动续标。导出请加 --export")
                    return
                print("    无效输入，请按 1/2/3/s/u/q")

    _save_progress(prog_path, state)
    print(f"\n[全部完成] {len(labels)}/{len(rows)} 条已标注。"
          f"运行 --export 生成回填 CSV")


def export(args: argparse.Namespace) -> None:
    task_path = Path(args.task) if args.task else \
        settings.paths.annotations_dir / "fine_task.csv"
    prog_path = _progress_path(args.annotator)
    state = _load_progress(prog_path)
    labels: dict = state["labels"]
    if not labels:
        sys.exit("[错误] 进度文件为空，先完成至少 1 条标注")

    fields, rows = _read_task_csv(task_path)
    if not rows:
        sys.exit("[错误] 任务文件为空")
    n_filled = 0
    for r in rows:
        lab = labels.get(r["task_id"])
        if lab:
            r["label"] = lab
            r["annotator"] = args.annotator
            n_filled += 1
    out = settings.paths.annotations_dir / f"fine_task_{args.annotator}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[T2-导出] {n_filled}/{len(rows)} 条 → {out}")
    print(f"  下一步: python -m experiments.data.annotate apply --task {out}")


COARSE_PROMPT = ("\n  → [1]全对 [2]等级错 [3]根因错 [4]幻觉标记错 [5]组合多项 "
                 "[v]看证据内容 [s]跳过 [u]撤销 [q]保存退出: ")


def _new_coarse_record(root_ok: str, level_ok: str, hall_ok: str,
                       corrected_level: str = "", corrected_root: str = "",
                       comment: str = "") -> dict:
    return {
        "root_cause_ok": root_ok, "level_ok": level_ok,
        "hallucination_ok": hall_ok,
        "corrected_level": corrected_level,
        "corrected_root_cause": corrected_root,
        "comment": comment,
    }


def _evidence_stats() -> dict:
    """task_id -> (supports数, 总边数, 证据specs列表)，供等级核对按 v 展开。"""
    from experiments.data.dataset import load_processed_samples
    stats = {}
    for ds in ("hdfs", "bgl"):
        for s in load_processed_samples(ds):
            specs = [(getattr(sp[0], "value", str(sp[0])),
                      getattr(sp[1], "value", str(sp[1])),
                      getattr(sp[3], "value", str(sp[3])),
                      float(sp[4]), str(sp[2]))
                     for sp in s.evidence_specs]
            n_sup = sum(1 for sp in specs if sp[2] == "supports")
            stats[s.sample_id] = (n_sup, len(specs), specs)
    return stats


def run_coarse(args: argparse.Namespace) -> None:
    """粗标 UI：一条样本一次按键即可完成（默认三项全对）。"""
    task_path = Path(args.task) if args.task else \
        settings.paths.annotations_dir / "coarse_task.csv"
    if not task_path.exists():
        sys.exit(f"[错误] 任务文件不存在: {task_path}")
    _, rows = _read_task_csv(task_path)
    if not rows:
        sys.exit("[错误] 任务文件为空")
    ev_stats = _evidence_stats()

    prog_path = _progress_path(args.annotator, "coarse")
    state = _load_progress(prog_path)
    labels: dict = state["labels"]          # task_id -> 记录 dict
    history: list[str] = []

    done_n = sum(1 for r in rows if r["task_id"] in labels)
    n = len(rows)
    print(f"[T2-粗标 UI] 标注人: {args.annotator} | 任务 {n} 条样本 | "
          f"已完成 {done_n}，待标 {n - done_n}")
    print("  核对口径（三条都看预填值是否站得住，不看证据细节）：")
    print("   根因: 预填根因是否与故障描述一致、能解释该故障")
    print("   等级: 看该样本证据能否支撑根因结论——")
    print("     3=症状+≥2类独立证据 | 2=症状+1条辅助证据（异常行/致病因素）")
    print("       1=仅1条症状级或边缘日志（方向明确但不足） | 0=正常/对照样本")
    print("     [相邻档容忍] 1<->2、2<->3 属天然模糊：若只是'再多/少一条证据'")
    print("     的差别，记 level_ok=y；仅明显错档（差≥2档或不合理）才记 n")
    print("   幻觉: 该样本是否被正确标记为幻觉样本（level 0 且证据为跨类型借边/无关）")
    print("  绝大多数样本三项全对，直接按 1；有问题才按 2/3/4，组合问题按 5")
    print()

    for i, r in enumerate(rows):
        tid = r["task_id"]
        if tid in labels:
            continue
        print("=" * 78)
        print(f"样本 {i + 1}/{n}  {tid}  "
              f"({r['dataset']} / {r['fault_type']})")
        print(f"  故障描述: {r['fault_description']}")
        print(f"  预填根因: {r['pre_root_cause']}")
        n_sup, n_all, ev_specs = ev_stats.get(tid, (-1, -1, []))
        ev_line = (f"证据构成: supports {n_sup} 条 / 共 {n_all} 条"
                   if n_sup >= 0 else "证据构成: (未找到样本)")
        print(f"  {ev_line}")
        print(f"  预填等级: level {r['pre_level']}  |  "
              f"预填根因正确: {r['pre_root_cause_correct']}  |  "
              f"预填幻觉标记: {r['pre_is_hallucination']}")
        while True:
            c = _ask(COARSE_PROMPT)
            if c == "1":
                labels[tid] = _new_coarse_record("y", "y", "y")
                history.append(tid)
            elif c == "2":
                lvl = _ask("    正确等级 0-3（回车=只记不填）: ")
                lvl = lvl if lvl in ("0", "1", "2", "3") else ""
                labels[tid] = _new_coarse_record("y", "n", "y",
                                                 corrected_level=lvl)
                history.append(tid)
            elif c == "3":
                rc = _ask("    修正根因（回车=只记不填）: ")
                labels[tid] = _new_coarse_record("n", "y", "y",
                                                 corrected_root=rc)
                history.append(tid)
            elif c == "4":
                labels[tid] = _new_coarse_record("y", "y", "n")
                history.append(tid)
            elif c == "5":
                rc_ok = _ask("    根因是否正确 [y/n，回车=y]: ") or "y"
                lv_ok = _ask("    等级是否正确 [y/n，回车=y]: ") or "y"
                hl_ok = _ask("    幻觉标记是否正确 [y/n，回车=y]: ") or "y"
                lvl = rc = ""
                if lv_ok == "n":
                    lvl = _ask("    正确等级 0-3（回车=只记不填）: ")
                    lvl = lvl if lvl in ("0", "1", "2", "3") else ""
                if rc_ok == "n":
                    rc = _ask("    修正根因（回车=只记不填）: ")
                labels[tid] = _new_coarse_record(
                    rc_ok if rc_ok in ("y", "n") else "y",
                    lv_ok if lv_ok in ("y", "n") else "y",
                    hl_ok if hl_ok in ("y", "n") else "y",
                    corrected_level=lvl, corrected_root=rc)
                history.append(tid)
            elif c == "v":
                if not ev_specs:
                    print("    (该样本无证据信息)")
                else:
                    print(f"    —— 证据内容（{len(ev_specs)} 条，仅供等级核对，"
                          "完成后重新选择）——")
                    for j, (src, et, rel, conf, content) in enumerate(ev_specs):
                        print(f"    [{j}] {src} / {et} / {rel} / conf={conf:.2f}")
                        print(f"        {content}")
                continue          # 不落标，重新出 prompt
            elif c == "s":
                print("    (跳过，之后可再标)")
                break
            elif c == "u":
                if history:
                    last = history.pop()
                    labels.pop(last, None)
                    state["labels"] = labels
                    _save_progress(prog_path, state)
                    print(f"    已撤销 {last}（该样本会在下轮列出）")
                else:
                    print("    没有可撤销的标注")
                break
            elif c == "q":
                _save_progress(prog_path, state)
                print(f"\n[进度已保存] {prog_path}；已完成 {len(labels)}/{n}，"
                      "下次运行自动续标。导出请加 --export")
                return
            else:
                print("    无效输入，请按 1/2/3/4/5/s/u/q")
                continue
            state["labels"] = labels
            _save_progress(prog_path, state)
            break

    _save_progress(prog_path, state)
    print(f"\n[全部完成] {len(labels)}/{n} 条已标注。运行 --export 生成回填 CSV")


def export_coarse(args: argparse.Namespace) -> None:
    task_path = Path(args.task) if args.task else \
        settings.paths.annotations_dir / "coarse_task.csv"
    prog_path = _progress_path(args.annotator, "coarse")
    state = _load_progress(prog_path)
    labels: dict = state["labels"]
    if not labels:
        sys.exit("[错误] 进度文件为空，先完成至少 1 条标注")
    fields, rows = _read_task_csv(task_path)
    if not rows:
        sys.exit("[错误] 任务文件为空")
    for r in rows:
        rec = labels.get(r["task_id"])
        if not rec:
            continue
        r["root_cause_ok"] = rec.get("root_cause_ok", "")
        r["level_ok"] = rec.get("level_ok", "")
        r["hallucination_ok"] = rec.get("hallucination_ok", "")
        r["corrected_level"] = rec.get("corrected_level", "")
        r["corrected_root_cause"] = rec.get("corrected_root_cause", "")
        r["comment"] = rec.get("comment", "")
        r["annotator"] = args.annotator
    out = settings.paths.annotations_dir / f"coarse_task_{args.annotator}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[T2-粗标导出] {len(labels)}/{len(rows)} 条 → {out}")
    print(f"  下一步: python -m experiments.data.annotate apply --task {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="experiments.data.annotate_ui", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotator", required=True, help="标注人代号")
    parser.add_argument("--task", default=None,
                        help="任务 CSV（默认按任务类型选 fine_task.csv / coarse_task.csv）")
    parser.add_argument("--kind", choices=("auto", "fine", "coarse"), default="auto",
                        help="任务类型；auto=按 CSV 列自动识别（缺 --task 时用 --kind 指定）")
    parser.add_argument("--export", action="store_true", help="导出回填 CSV")
    parser.add_argument("--show-pre", action="store_true",
                        help="显示自动预标（默认盲标，防止锚定偏差）")
    args = parser.parse_args(argv)

    kind = args.kind
    if kind == "auto":
        kind = "fine"
        if args.task:
            fields, _ = _read_task_csv(Path(args.task))
            if "root_cause_ok" in fields:
                kind = "coarse"

    if args.export:
        if kind == "coarse":
            export_coarse(args)
        else:
            export(args)
    else:
        if kind == "coarse":
            run_coarse(args)
        else:
            run(args)


if __name__ == "__main__":
    main()
