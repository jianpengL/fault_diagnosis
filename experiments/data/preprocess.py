"""BGL / HDFS 原始日志预处理：解析 → Drain3 模板化 → 会话/时间窗切分 → FaultSample。

对应 TASKS.md 的 T1（数据集预处理）。支持 LogHub 全量原始日志
（BGL.log 约 4.7M 行、HDFS_v1 约 11M 行），全程流式读取，
内存只与保留的会话窗口数相关，不会把整份日志读进内存。

用法::

    # 1) 先用仓库自带的 2k 样例验证解析器（几秒即可）
    python -m experiments.data.preprocess --dataset hdfs --raw data/loghub/HDFS --n 20 \
        --out data/samples/_hdfs_demo.json

    # 2) 全量日志（解压后的原始目录）：默认按故障类型分层抽样，生成 2000 条样本池
    python -m experiments.data.preprocess --dataset hdfs --raw data/raw/hdfs --n 2000
    python -m experiments.data.preprocess --dataset bgl  --raw data/raw/bgl  --n 2000

    # 主实验直接使用全部样本池（data/samples/<dataset>_samples.json，各对比系统同输入）：
    #   stratified_sample() 仅用于阈值标定、多种子稳健性检验等子抽样场景

输出 ``data/samples/{hdfs,bgl}_samples.json``，可直接被
``experiments.data.dataset.load_hdfs_samples`` / ``load_bgl_samples`` 读取。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import settings
from experiments.data.dataset import FaultSample, save_samples
from src.evidence_graph.models import Relation


# ============================================================
# 通用：日志记录、模板化、时间解析
# ============================================================

@dataclass
class LogRecord:
    """一条解析后的日志记录。"""
    ts: float                 # epoch 秒
    level: str                # INFO / WARN / ERROR / FATAL ...
    component: str            # 组件（HDFS: dfs.DataNode$PacketResponder, BGL: KERNEL）
    message: str              # 日志正文
    node: str = ""            # 主机节点（BGL 有，HDFS 无）
    alert: str = "-"          # BGL 告警标签，"-" 表示非告警


_LEVEL_RANK = {"FATAL": 4, "SEVERE": 4, "ERROR": 3, "WARN": 2, "WARNING": 2, "INFO": 1}

# 判定「异常行」的关键词（HDFS 的 "terminating" 属于正常流程，故不收录）
_ERROR_RE = re.compile(
    r"error|exception|fail(?:ed|ure)?|fatal|timeout|timed out|refused|reset by peer|"
    r"corrupt|checksum|no space|denied|abort|panic|unreachable|broken pipe|"
    r"cannot|unable to|terminated with",
    re.IGNORECASE,
)


def _level(raw: str) -> str:
    lv = raw.strip().upper()
    return {"WARNING": "WARN", "SEVERE": "FATAL", "ERR": "ERROR"}.get(lv, lv)


def _is_error(rec: LogRecord) -> bool:
    return _LEVEL_RANK.get(rec.level, 0) >= 3 or bool(_ERROR_RE.search(rec.message))


# Java 堆栈续行：缩进行 / "at ..." / "Caused by" / "java.io.IOException: ..."
_CONT_RE = re.compile(r"^(?:\s|at\s|Caused by|\.\.\.|[A-Za-z_$][\w.$]*(?:Exception|Error)\b)")


def _looks_like_continuation(line: str) -> bool:
    s = line.strip()
    return bool(s) and bool(_CONT_RE.match(line.lstrip("\ufeff")) or _CONT_RE.match(s))


def _mask_template(message: str) -> str:
    """Drain3 不可用时的退化模板：把变量替换为占位符。"""
    s = re.sub(r"blk_-?\d+", "<BLK>", message)
    s = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<IP>", s)
    s = re.sub(r"\b[0-9a-fA-F]{8,}\b", "<HEX>", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "<NUM>", s)
    return s


class TemplateExtractor:
    """Drain3 在线模板化；未安装 drain3 时自动退化为正则掩码。"""

    def __init__(self, use_drain: bool = True, sim_th: float = 0.4):
        self._miner = None
        self._cache: dict[str, tuple[int, str]] = {}
        if use_drain:
            try:
                from drain3 import TemplateMiner
                from drain3.template_miner_config import TemplateMinerConfig

                cfg = TemplateMinerConfig()
                cfg.drain_sim_th = sim_th
                cfg.drain_depth = 4
                cfg.profiling_enabled = False
                self._miner = TemplateMiner(config=cfg)
            except Exception as exc:  # pragma: no cover - 环境相关
                print(f"[warn] Drain3 不可用（{exc}），退化为正则掩码模板")

    def add(self, message: str) -> tuple[int, str]:
        """返回 (cluster_id, template)。"""
        cached = self._cache.get(message)
        if cached is not None:
            return cached
        if self._miner is not None:
            try:
                res = self._miner.add_log_message(message)
                pair = (int(res["cluster_id"]), str(res["template_mined"]))
                self._cache[message] = pair
                return pair
            except Exception:  # pragma: no cover - 运行期降级
                self._miner = None
        pair = (hash(_mask_template(message)) & 0x7FFFFFFF, _mask_template(message))
        self._cache[message] = pair
        return pair


@contextmanager
def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            yield f
    else:
        with open(path, encoding="utf-8", errors="ignore") as f:
            yield f


def _iter_log_files(raw: Path) -> list[Path]:
    """列出原始日志文件（排除 structured/templates 等派生 CSV）。"""
    if raw.is_file():
        return [raw]
    files: list[Path] = []
    for p in sorted(raw.rglob("*")):
        if not p.is_file():
            continue
        name = p.name.lower()
        if any(k in name for k in ("structured", "templates", "anomaly_label", "event_traces")):
            continue
        if p.suffix.lower() in (".log", ".txt") or name.endswith(".log.gz"):
            files.append(p)
    return files


# ============================================================
# HDFS（v1）解析
# ============================================================

_HDFS_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+"
    r"(?P<component>[^:]+):\s?(?P<message>.*)$"
)
_BLOCK_RE = re.compile(r"(blk_-?\d+)")


def _hdfs_ts(date6: str, time6: str) -> float:
    """081109 203615 → epoch 秒（年份取 2000+yy，HDFS_v1 为 2008 年）。"""
    try:
        return datetime(
            2000 + int(date6[:2]), int(date6[2:4]), int(date6[4:6]),
            int(time6[:2]), int(time6[2:4]), int(time6[4:6]),
            tzinfo=timezone.utc,
        ).timestamp()
    except ValueError:
        return 0.0


def parse_hdfs_line(line: str) -> LogRecord | None:
    """解析 HDFS_v1 原始日志行：``081109 203615 148 INFO dfs.X: message``。"""
    m = _HDFS_RE.match(line.strip())
    if not m:
        return None
    return LogRecord(
        ts=_hdfs_ts(m.group("date"), m.group("time")),
        level=_level(m.group("level")),
        component=m.group("component").strip(),
        message=m.group("message").strip(),
    )


def load_hdfs_labels(raw: Path) -> dict[str, str]:
    """读取 ``anomaly_label.csv``（BlockId,Label），无文件时返回空字典。"""
    for name in ("anomaly_label.csv", "anomaly_label.csv.gz"):
        path = raw / name
        if not path.exists():
            continue
        labels: dict[str, str] = {}
        with _open_text(path) as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    continue
                bid, label = row[0].strip(), row[1].strip().lower()
                if not bid.lower().startswith("blk_"):
                    continue  # 表头
                labels[bid] = label
        return labels
    return {}


def read_hdfs_sessions(raw: Path,
                       labels: dict[str, str],
                       max_sessions: int,
                       max_lines_per_session: int = 60,
                       max_lines: int = 0,
                       keep_blocks: set[str] | None = None,
                       ) -> dict[str, list[LogRecord]]:
    """流式读取 HDFS 日志，按 block id 聚合会话。

    - 有 ``anomaly_label.csv`` 时只保留有标签的 block（标签是论文的 ground truth）；
    - 无标签时（如仓库自带 2k 样例）保留全部 block，由异常关键词判定；
    - ``keep_blocks`` 非空时只保留集合内的 block，用于「全量扫描 + 分层抽样」：
      先把标签文件里的异常块 + 抽样正常块作为目标集，再扫全部日志行，
      既保证覆盖全部 11M 行，又不会把 57 万个 block 全塞进内存；
    - Java 堆栈续行（``\\tat ...`` / ``Caused by``）拼接到上一条记录，
      否则 "Got exception while serving blk_x:" 之后的异常类型会全部丢失。
    """
    sessions: dict[str, list[LogRecord]] = defaultdict(list)
    n_lines = 0
    last_rec: LogRecord | None = None

    for path in _iter_log_files(raw):
        print(f"  读取 {path.name} ...", flush=True)
        last_rec = None
        with _open_text(path) as f:
            for line in f:
                n_lines += 1
                if max_lines and n_lines > max_lines:
                    return dict(sessions)
                if n_lines % 500_000 == 0:
                    print(f"    已读 {n_lines/1e6:.1f}M 行，会话 {len(sessions)}", flush=True)

                rec = parse_hdfs_line(line)
                if rec is None:
                    stripped = line.strip()
                    # 堆栈续行：接到上一条同 block 记录（否则 "Got exception ...:" 后无异常类型）
                    if last_rec is not None and _looks_like_continuation(line):
                        if len(last_rec.message) < 600:
                            last_rec.message = f"{last_rec.message} | {stripped}"
                    continue

                m = _BLOCK_RE.search(rec.message)
                if not m:
                    last_rec = None
                    continue
                bid = m.group(1)
                if labels and bid not in labels:
                    last_rec = None
                    continue
                if keep_blocks is not None and bid not in keep_blocks:
                    last_rec = None
                    continue
                bucket = sessions[bid]
                if len(bucket) < max_lines_per_session:
                    bucket.append(rec)
                    last_rec = rec
                if max_sessions and len(sessions) >= max_sessions:
                    return dict(sessions)
    return dict(sessions)


# ============================================================
# BGL 解析
# ============================================================

_BGL_RE = re.compile(
    r"^(?P<alert>-|\S+)\s+(?P<epoch>\d{9,11})\s+(?P<date>\d{4}\.\d{2}\.\d{2})\s+"
    r"(?P<node>\S+)\s+(?P<dt>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\s+"
    r"(?P<node2>\S+)\s+(?P<source>\S+)\s+(?P<component>\S+)\s+(?P<level>[A-Z]+)\s+"
    r"(?P<message>.*)$"
)


def parse_bgl_line(line: str) -> LogRecord | None:
    """解析 BGL 原始日志行。

    格式：``告警标签 时间戳 日期 节点 精确时间 节点 来源 组件 级别 正文``，
    首列为 ``-`` 表示非告警，其余为告警类别（APPSEV/KERNDTLB...）。
    """
    s = line.strip()
    if not s:
        return None
    m = _BGL_RE.match(s)
    if m:
        return LogRecord(
            ts=float(m.group("epoch")),
            level=_level(m.group("level")),
            component=f"{m.group('source')} {m.group('component')}",
            message=m.group("message").strip(),
            node=m.group("node"),
            alert=m.group("alert"),
        )
    # 容错：少数行长不一致时按 9 个字段切分
    parts = s.split(maxsplit=9)
    if len(parts) == 10 and parts[0] == "-" or (len(parts) == 10 and parts[1].isdigit()):
        try:
            return LogRecord(
                ts=float(parts[1]), level=_level(parts[8]),
                component=f"{parts[6]} {parts[7]}", message=parts[9],
                node=parts[3], alert=parts[0],
            )
        except ValueError:
            return None
    return None


def read_bgl_windows(raw: Path,
                     window_min: int = 30,
                     max_windows: int = 4000,
                     max_lines: int = 0,
                     cooldown_s: int = 300,
                     ) -> tuple[list[list[LogRecord]], list[list[LogRecord]]]:
    """流式读取 BGL 日志，按「节点 + 时间窗」切片。

    返回 (告警窗口, 无告警窗口)。每个节点维护一个最近 ``window_min`` 分钟的
    滑动窗口，命中告警时快照整窗（同节点 5 分钟冷却），避免同一故障重复计数。
    """
    window_s = window_min * 60
    # maxlen 兜底：极端情况下（同一节点 30 分钟内日志极多）限制单节点窗口内存
    by_node: dict[str, deque[LogRecord]] = defaultdict(lambda: deque(maxlen=500))
    alert_windows: list[list[LogRecord]] = []
    clean_windows: list[list[LogRecord]] = []
    last_alert_emit: dict[str, float] = {}
    last_clean_emit: dict[str, float] = {}
    n_lines = 0

    for path in _iter_log_files(raw):
        print(f"  读取 {path.name} ...", flush=True)
        with _open_text(path) as f:
            for line in f:
                n_lines += 1
                if max_lines and n_lines > max_lines:
                    return alert_windows, clean_windows
                if n_lines % 500_000 == 0:
                    print(f"    已读 {n_lines/1e6:.1f}M 行，窗口 {len(alert_windows)}", flush=True)
                rec = parse_bgl_line(line)
                if rec is None:
                    continue
                node = rec.node or "unknown"
                dq = by_node[node]
                dq.append(rec)
                while dq and rec.ts - dq[0].ts > window_s:
                    dq.popleft()

                if rec.alert != "-":
                    if rec.ts - last_alert_emit.get(node, -1e18) >= cooldown_s:
                        alert_windows.append(list(dq))
                        last_alert_emit[node] = rec.ts
                elif (rec.ts - last_clean_emit.get(node, -1e18) >= window_s
                      and len(dq) >= 5):
                    clean_windows.append(list(dq))
                    last_clean_emit[node] = rec.ts

                if len(alert_windows) >= max_windows:
                    return alert_windows, clean_windows
    return alert_windows, clean_windows


# ============================================================
# 根因推断：日志内容 → (故障类型, 中文根因模板)
# ============================================================

_HDFS_ROOT_RULES: list[tuple[re.Pattern, str, str]] = [
    (re.compile(r"no space|disk.*full|volume failure|failed volume|disk check", re.I),
     "disk", "DataNode 本地磁盘空间/卷异常，block {bid} 无法落盘写入"),
    (re.compile(r"corrupt|checksum|verification failed|meta file", re.I),
     "data_corruption", "block {bid} 副本校验失败，数据块或元数据损坏"),
    (re.compile(r"connection reset|connection refused|timed? ?out|unreachable|broken pipe|socket", re.I),
     "network", "DataNode 与其他节点间网络异常，block {bid} 传输中断"),
    (re.compile(r"DataXceiver|PacketResponder|writeBlock|readBlock", re.I),
     "network", "DataNode 数据通道异常，block {bid} 读写失败（对端连接中断或超时）"),
    (re.compile(r"out ?of ?memory|gc overhead|heap", re.I),
     "memory", "DataNode JVM 内存不足，block {bid} 处理失败"),
    (re.compile(r"permission denied|unauthorized", re.I),
     "security", "HDFS 访问权限校验失败，block {bid} 操作被拒绝"),
]

_BGL_ALERT_TO_FAULT: dict[str, str] = {
    "APPREAD": "network", "APPSEV": "network", "APPTO": "network", "APPRES": "network",
    "KERNREC": "network",
    "KERNDTLB": "memory", "KERNSTOR": "memory",
    "KERNRTSP": "service_crash", "KERNTERM": "service_crash",
    "KERNMNTF": "disk", "APPOUT": "disk", "MMCS": "disk",
    "APPCHILD": "config",
}

_BGL_ROOT_TMPL: dict[str, str] = {
    "APPREAD": "通信链路中断：节点 {node} 上 ciod 无法读取控制流消息前缀（socket 断开）",
    "APPSEV": "通信链路中断：节点 {node} 上 ciod socket 被远端重置（Link severed）",
    "APPTO": "网络拥塞或目标不可达：节点 {node} 连接超时（Connection timed out）",
    "APPRES": "网络异常：节点 {node} socket 连接被对端重置（Connection reset by peer）",
    "KERNREC": "网络硬件错误：节点 {node} 树网络收到错误类型数据包",
    "KERNDTLB": "内存管理单元异常：节点 {node} 数据 TLB 错误，疑似内存硬件故障或地址越界",
    "KERNSTOR": "内存子系统故障：节点 {node} 数据存储中断，DDR/L3 缓存可能发生不可纠正错误",
    "KERNRTSP": "运行时系统崩溃：节点 {node} rts panic，通常由不可恢复的硬件或软件错误触发",
    "KERNTERM": "内核级致命错误：节点 {node} rts kernel terminated，消息头异常导致内核终止",
    "KERNMNTF": "存储挂载失败：节点 {node} Lustre 文件系统挂载失败，磁盘或网络存储不可用",
    "APPOUT": "存储 I/O 错误：节点 {node} ciod 无法切换工作目录，文件系统 I/O 异常",
    "APPCHILD": "配置错误：节点 {node} 节点映射文件损坏或无子进程可用，ciod 初始化失败",
}


def _infer_hdfs_root(message: str, bid: str) -> tuple[str, str]:
    for pattern, ft, tmpl in _HDFS_ROOT_RULES:
        if pattern.search(message):
            return ft, tmpl.format(bid=bid)
    return "service_crash", f"HDFS block {bid} 处理过程中抛出异常并终止"


def _infer_bgl_root(alert: str, message: str, node: str) -> tuple[str, str]:
    ft = _BGL_ALERT_TO_FAULT.get(alert)
    if ft is not None:
        return ft, _BGL_ROOT_TMPL.get(alert, f"节点 {node} 触发 {alert} 硬件告警").format(node=node)
    # 未知告警类型：退回关键词推断
    for pattern, rft, tmpl in _HDFS_ROOT_RULES:
        if pattern.search(message):
            return rft, tmpl.format(bid=f"节点 {node}")
    return "service_crash", f"节点 {node} 触发 {alert} 告警：{message[:80]}"


# ============================================================
# 分层抽样（按故障类型配额，保证类型覆盖均衡）
# ============================================================

def _hdfs_fault_key(bid: str, recs: list[LogRecord]) -> str:
    """会话 → 故障类型 key（与 _build_hdfs_sample 的根因推断口径一致）。"""
    errors = [r for r in recs if _is_error(r)]
    errors.sort(key=lambda r: (-_LEVEL_RANK.get(r.level, 0), r.ts))
    primary = errors[0] if errors else recs[-1]
    return _infer_hdfs_root(f"{primary.component} {primary.message}", bid)[0]


def _bgl_fault_key(window: list[LogRecord]) -> str:
    """窗口 → 故障类型 key（取窗口内占主导的告警类别）。"""
    alert_cnt = Counter(r.alert for r in window if r.alert != "-")
    if not alert_cnt:
        return "service_crash"
    alert, _ = alert_cnt.most_common(1)[0]
    first = next(r for r in window if r.alert == alert)
    return _infer_bgl_root(alert, first.message, first.node or "unknown")[0]


def _stratified_pick(candidates: list, key_fn, quota: int,
                     rng: random.Random) -> list:
    """按 ``key_fn`` 分层抽取 ``quota`` 个候选。

    分配策略：每类先均分底额（不超过类大小），剩余名额在未满的类之间
    轮转补齐（避免大类垄断）；类内用 ``rng`` 随机抽（论文口径为
    「分层随机抽样」）。
    """
    groups: dict[str, list] = defaultdict(list)
    for c in candidates:
        groups[key_fn(c)].append(c)
    for items in groups.values():
        rng.shuffle(items)

    keys = sorted(groups, key=lambda k: -len(groups[k]))
    if not keys or quota <= 0:
        return []

    alloc: dict[str, int] = {k: 0 for k in keys}
    remaining = quota
    base = quota // len(keys)
    for k in keys:
        take = min(base, len(groups[k]))
        alloc[k] = take
        remaining -= take

    # 剩余名额轮转分配给还有存货的类
    while remaining > 0:
        progressed = False
        for k in keys:
            if remaining <= 0:
                break
            if alloc[k] < len(groups[k]):
                alloc[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    picked: list = []
    for k in keys:
        picked.extend(groups[k][:alloc[k]])
    return picked


# ============================================================
# 样本构造
# ============================================================

def _content(rec: LogRecord, tag: str = "") -> str:
    prefix = f"[{tag}] " if tag else ""
    text = f"{prefix}{rec.level} {rec.component}: {rec.message}"
    return text[:300]


_ROLE_WEIGHT = {
    "直接症状": 1.00,   # 直接指向故障现象，信息量最高
    "致病因素": 0.75,   # 解释成因，但需与症状联合才成立
    "历史先例": 0.45,   # 只说明"这类问题曾出现"，不指向本案例根因
    "上下文信息": 0.00,  # 无关边，不计入充分性
}
# 切点依据典型分数：仅症状≈0.9（临界 1）；症状+单类辅助证据≈1.1~1.5（弱充分 2）；
# 症状+两类独立证据≈1.7~2.2（充分 3）。切点取区间下沿留容差。
_LEVEL_CUTS = (1.6, 1.1, 0.7)


def _sufficiency_level(specs: list[tuple]) -> int:
    """证据加权累积 → 四级因果充分性（BGL/HDFS 共用口径）。

    ``score = Σ 置信度 × 角色权重``，体现证据边际贡献递减：同源重复证据、
    全量日志中的通用先例（如 BGL 的 KERNSTOR 出现上万次）不应等效于独立症状。
    分档（_LEVEL_CUTS）：≥1.6→3（充分）、≥1.1→2（弱充分）、≥0.7→1（临界）、
    其余→0。与 VRC 的 k_min 语义一致：能独立支撑结论的证据越多、越特异，
    判定越充分。注意一般异常样本 level 下限为 1（max(1, ...)），
    仅正常/对照样本取 0。
    """
    score = 0.0
    for spec in specs:
        if spec[3] is not Relation.SUPPORTS:
            continue
        score += float(spec[4]) * _ROLE_WEIGHT.get(spec[1], 0.5)
    for level, cut in zip((3, 2, 1), _LEVEL_CUTS):
        if score >= cut:
            return level
    return 0


def _build_hdfs_sample(bid: str,
                       recs: list[LogRecord],
                       is_fault: bool,
                       extractor: TemplateExtractor,
                       rng: random.Random,
                       idx: int,
                       error_tpl_counts: Counter | None = None,
                       ) -> FaultSample:
    recs = sorted(recs, key=lambda r: r.ts)
    errors = [r for r in recs if _is_error(r)]
    errors.sort(key=lambda r: (-_LEVEL_RANK.get(r.level, 0), r.ts))
    tpl_of = {id(r): extractor.add(r.message) for r in recs}

    if not is_fault:
        routine = [r for r in recs if r.level == "INFO"][:3] or recs[:3]
        specs = [
            ("原始日志", "直接症状", _content(r, "HDFS"), Relation.IRRELEVANT, 0.32)
            for r in routine[:2]
        ]
        specs.append(("工具输出", "上下文信息",
                      f"HDFS block {bid} 会话仅含正常模板：{tpl_of[id(routine[0])][1]}",
                      Relation.IRRELEVANT, 0.28))
        return FaultSample(
            sample_id=f"hdfs_normal_{idx:04d}", dataset="hdfs",
            fault_description=(f"[HDFS 对照] block {bid} 只有正常 INFO 日志，"
                               f"被误判为写入故障（{tpl_of[id(routine[0])][1]}）"),
            fault_type=rng.choice(["disk", "network", "service_crash"]),
            root_cause="block 处理流程正常，日常副本迁移被误判为故障（无真实根因）",
            root_cause_correct=False, sufficiency_level=0,
            is_hallucination=True, evidence_specs=specs,
        )

    primary = errors[0] if errors else recs[-1]
    # 组件名常含关键信息（如 dfs.DataNode$DataXceiver），一并参与根因推断
    fault_type, root_cause = _infer_hdfs_root(f"{primary.component} {primary.message}", bid)
    desc_tail = f"{primary.component} 报 {primary.message[:160]}"

    specs: list[tuple] = [
        ("原始日志", "直接症状", _content(primary, "HDFS"), Relation.SUPPORTS, 0.88),
    ]
    # 不同模板的第二条异常 → 致病因素
    seen_tpl = {tpl_of[id(primary)][1]}
    for r in errors[1:]:
        tpl = tpl_of[id(r)][1]
        if tpl in seen_tpl:
            continue
        seen_tpl.add(tpl)
        specs.append(("原始日志", "致病因素", _content(r, "HDFS"), Relation.SUPPORTS, 0.78))
        if len(specs) >= 3:
            break
    # 组件内非异常但高频的模板 → 弱支持
    if len(specs) >= 2 and len(specs) < 4:
        comp = primary.component
        peers = [r for r in recs if r.component == comp and r is not primary and not _is_error(r)]
        if peers:
            specs.append(("原始日志", "致病因素", _content(peers[-1], "HDFS"), Relation.SUPPORTS, 0.66))
    # 同模板在会话内反复出现 / 全量日志中反复出现 → 历史先例
    tpl_counter = Counter(t for _, t in tpl_of.values())
    top_tpl, top_cnt = tpl_counter.most_common(1)[0]
    if top_cnt > 1:
        specs.append(("RAG案例", "历史先例",
                      f"block {bid} 会话中模板重复出现 {top_cnt} 次：{top_tpl}",
                      Relation.SUPPORTS, 0.55))
    primary_tpl = tpl_of[id(primary)][1]
    global_cnt = (error_tpl_counts or Counter()).get(primary_tpl, 0)
    if global_cnt > max(top_cnt, 1):
        specs.append(("RAG案例", "历史先例",
                      f"全量日志中同一异常模板出现 {global_cnt} 次：{primary_tpl}",
                      Relation.SUPPORTS, 0.60))
    # 一条无关常规日志 → 噪声边（给 VRC/GNN 提供区分度）
    routine = [r for r in recs if not _is_error(r) and r is not primary]
    if routine:
        specs.append(("工具输出", "上下文信息", _content(routine[0], "HDFS"),
                      Relation.IRRELEVANT, 0.35))
    else:
        specs.append(("工具输出", "上下文信息",
                      f"知识库：HDFS {fault_type} 类故障的常见诱因（通用知识，非本案例直接证据）",
                      Relation.IRRELEVANT, 0.30))

    level = max(1, _sufficiency_level(specs))

    return FaultSample(
        sample_id=f"hdfs_anomaly_{bid[-12:]}_{idx:04d}", dataset="hdfs",
        fault_description=f"[HDFS] block {bid} 写入/复制异常：{desc_tail}",
        fault_type=fault_type, root_cause=root_cause,
        root_cause_correct=True, sufficiency_level=level,
        is_hallucination=False, evidence_specs=specs,
    )


def _build_bgl_sample(window: list[LogRecord],
                      is_fault: bool,
                      extractor: TemplateExtractor,
                      alert_counts: Counter,
                      idx: int,
                      ) -> FaultSample:
    window = sorted(window, key=lambda r: r.ts)
    alerts = [r for r in window if r.alert != "-"]
    tpl_of = {id(r): extractor.add(r.message) for r in window}

    if not is_fault or not alerts:
        routine = [r for r in window if r.level == "INFO"][:3] or window[:3]
        node = routine[0].node or "unknown"
        specs = [
            ("原始日志", "直接症状", _content(r, "BGL"), Relation.IRRELEVANT, 0.30)
            for r in routine[:2]
        ]
        specs.append(("系统指标", "上下文信息",
                      f"节点 {node} 无告警，常规巡检日志正常", Relation.IRRELEVANT, 0.28))
        return FaultSample(
            sample_id=f"bgl_normal_{idx:04d}", dataset="bgl",
            fault_description=f"[BGL 对照] 节点 {node} 窗口内无告警，仅常规巡检日志",
            fault_type="service_crash",
            root_cause="节点运行正常，例行巡检日志被误判为故障（无真实根因）",
            root_cause_correct=False, sufficiency_level=0,
            is_hallucination=True, evidence_specs=specs,
        )

    alerts.sort(key=lambda r: (-_LEVEL_RANK.get(r.level, 0), r.ts))
    alert = alerts[0]
    node = alert.node or "unknown"
    fault_type, root_cause = _infer_bgl_root(alert.alert, alert.message, node)

    specs: list[tuple] = [
        ("原始日志", "直接症状", _content(alert, f"BGL {alert.alert}"), Relation.SUPPORTS, 0.90),
    ]
    seen_tpl = {tpl_of[id(alert)][1]}
    for r in window:
        if r is alert or not _is_error(r):
            continue
        tpl = tpl_of[id(r)][1]
        if tpl in seen_tpl:
            continue
        seen_tpl.add(tpl)
        specs.append(("原始日志", "致病因素", _content(r, "BGL"), Relation.SUPPORTS, 0.74))
        if len(specs) >= 3:
            break
    if alert_counts.get(alert.alert, 0) > 1:
        specs.append(("RAG案例", "历史先例",
                      f"全量日志中 {alert.alert} 类告警出现 {alert_counts[alert.alert]} 次",
                      Relation.SUPPORTS, 0.58))
    # 告警级别达到 ERROR/FATAL 才认为硬件/内核错误计数可信上升（INFO 级仅提示）
    if _LEVEL_RANK.get(alert.level, 0) >= 3:
        specs.append(("系统指标", "致病因素",
                      f"节点 {node} 触发 {alert.alert} 告警，硬件/内核错误计数上升",
                      Relation.SUPPORTS, 0.70))
    routine = [r for r in window if not _is_error(r) and r is not alert]
    if routine:
        specs.append(("工具输出", "上下文信息", _content(routine[0], "BGL"),
                      Relation.IRRELEVANT, 0.35))
    else:
        specs.append(("工具输出", "上下文信息",
                      f"知识库：BGL {fault_type} 类告警的常见诱因（通用知识，非本案例直接证据）",
                      Relation.IRRELEVANT, 0.30))

    level = max(1, _sufficiency_level(specs))

    return FaultSample(
        sample_id=f"bgl_{alert.alert}_{idx:04d}", dataset="bgl",
        fault_description=f"[BGL] 节点 {node} 触发 {alert.alert} 告警：{alert.message[:160]}",
        fault_type=fault_type, root_cause=root_cause,
        root_cause_correct=True, sufficiency_level=level,
        is_hallucination=False, evidence_specs=specs,
    )


# ============================================================
# 主流程
# ============================================================

def _default_raw(dataset: str) -> Path:
    for cand in (settings.paths.raw_dir / dataset, settings.paths.loghub_dir / dataset.upper()):
        if cand.exists():
            return cand
    return settings.paths.raw_dir / dataset


def _report(samples: list[FaultSample], dataset: str, out: Path) -> None:
    levels = Counter(s.sufficiency_level for s in samples)
    types = Counter(s.fault_type for s in samples)
    print(f"\n[{dataset}] 样本 {len(samples)} 条 → {out}")
    print(f"  充分性分布: {dict(sorted(levels.items()))}")
    print(f"  故障类型  : {dict(types.most_common())}")
    print(f"  幻觉/对照 : {sum(1 for s in samples if s.is_hallucination)} 条")
    print(f"  证据条数  : 均值 {sum(len(s.evidence_specs) for s in samples)/max(len(samples),1):.1f}")


def preprocess_hdfs(raw: Path, n: int, args, extractor: TemplateExtractor) -> list[FaultSample]:
    labels = load_hdfs_labels(raw)
    print(f"[HDFS] 标签文件: {'已加载 ' + str(len(labels)) + ' 个 block' if labels else '未找到（按异常关键词判定）'}")
    max_sessions = args.max_sessions or max(n * 20, 500)
    keep_blocks: set[str] | None = None
    if getattr(args, "full_scan", False) and labels:
        abnormal = [b for b, lb in labels.items() if lb != "normal"]
        normal_blocks = [b for b, lb in labels.items() if lb == "normal"]
        rng = random.Random(args.seed)
        rng.shuffle(abnormal)
        rng.shuffle(normal_blocks)
        n_normal_keep = max(n * 3, 3000)
        keep_blocks = set(abnormal) | set(normal_blocks[:n_normal_keep])
        max_sessions = 0  # 不限制会话数，扫完全部日志行
        print(f"[HDFS] 全量扫描模式: 目标 block 异常 {len(abnormal)} + 正常 {min(len(normal_blocks), n_normal_keep)}，"
              f"跳过其余 {len(labels) - len(keep_blocks)} 个 block")
    sessions = read_hdfs_sessions(
        raw, labels, max_sessions,
        max_lines_per_session=args.max_lines_per_session,
        max_lines=args.max_lines,
        keep_blocks=keep_blocks,
    )
    print(f"[HDFS] 会话数: {len(sessions)}")

    fault, normal = [], []
    for bid, recs in sessions.items():
        label = labels.get(bid)
        if label == "anomaly" or (label is None and any(_is_error(r) for r in recs)):
            fault.append((bid, recs))
        else:
            normal.append((bid, recs))

    def score(item):
        bid, recs = item
        return (len({r.component for r in recs}), sum(1 for r in recs if _is_error(r)))

    fault.sort(key=score, reverse=True)
    normal.sort(key=lambda kv: len(kv[1]), reverse=True)

    n_normal = max(1, n // 10) if normal else 0
    n_fault = max(0, n - n_normal)
    if args.stratified:
        rng_pick = random.Random(args.seed + 1)
        chosen_fault = _stratified_pick(fault, lambda it: _hdfs_fault_key(it[0], it[1]),
                                        n_fault, rng_pick)
    else:
        chosen_fault = fault[:n_fault]
    chosen_normal = normal[:n_normal]
    if len(chosen_fault) < n_fault:
        print(f"[warn] 异常会话仅 {len(chosen_fault)} 条（目标 {n_fault}），不足部分用对照会话补足")
        chosen_normal += normal[n_normal: n_normal + (n_fault - len(chosen_fault))]
    if not chosen_fault and not chosen_normal:
        raise SystemExit("[error] 未解析出任何 HDFS 会话，请检查 --raw 目录与日志格式")

    # 统计全量异常模板频次（供「历史先例」证据使用，只对异常行做模板化以控制开销）
    error_tpl_counts: Counter = Counter()
    for _, recs in sessions.items():
        for r in recs:
            if _is_error(r):
                error_tpl_counts[extractor.add(r.message)[1]] += 1

    rng = random.Random(args.seed)
    samples = [
        _build_hdfs_sample(bid, recs, True, extractor, rng, i, error_tpl_counts)
        for i, (bid, recs) in enumerate(chosen_fault)
    ]
    samples += [
        _build_hdfs_sample(bid, recs, False, extractor, rng, i, error_tpl_counts)
        for i, (bid, recs) in enumerate(chosen_normal)
    ]
    return samples


def preprocess_bgl(raw: Path, n: int, args, extractor: TemplateExtractor) -> list[FaultSample]:
    max_windows = args.max_sessions or max(n * 20, 500)
    alert_windows, clean_windows = read_bgl_windows(
        raw, window_min=args.window_min, max_windows=max_windows, max_lines=args.max_lines,
    )
    print(f"[BGL] 告警窗口: {len(alert_windows)}，无告警窗口: {len(clean_windows)}")
    if not alert_windows and not clean_windows:
        raise SystemExit("[error] 未解析出 BGL 日志行，请检查 --raw 目录与日志格式")

    alert_counts: Counter = Counter()
    for win in alert_windows:
        for r in win:
            if r.alert != "-":
                alert_counts[r.alert] += 1

    # 告警窗口按告警级别排序，优先保留高严重度样本
    def win_score(win):
        return max((_LEVEL_RANK.get(r.level, 0) for r in win if r.alert != "-"), default=0)

    alert_windows.sort(key=win_score, reverse=True)

    n_normal = max(1, n // 10) if clean_windows else 0
    n_fault = max(0, n - n_normal)
    if args.stratified:
        rng_pick = random.Random(args.seed + 1)
        chosen_fault = _stratified_pick(alert_windows, _bgl_fault_key, n_fault, rng_pick)
    else:
        chosen_fault = alert_windows[:n_fault]
    chosen_clean = clean_windows[:n_normal]
    if len(chosen_fault) < n_fault:
        print(f"[warn] 告警窗口仅 {len(chosen_fault)} 个（目标 {n_fault}），用无告警窗口补足")
        chosen_clean += clean_windows[n_normal: n_normal + (n_fault - len(chosen_fault))]

    rng = random.Random(args.seed)
    samples = [
        _build_bgl_sample(win, True, extractor, alert_counts, i)
        for i, win in enumerate(chosen_fault)
    ]
    samples += [
        _build_bgl_sample(win, False, extractor, alert_counts, i)
        for i, win in enumerate(chosen_clean)
    ]
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="BGL/HDFS 日志预处理 → FaultSample JSON")
    parser.add_argument("--dataset", choices=["bgl", "hdfs"], required=True)
    parser.add_argument("--raw", default=None, help="原始日志目录/文件（默认 data/raw/<dataset>）")
    parser.add_argument("--out", default=None, help="输出 JSON（默认 data/samples/<dataset>_samples.json）")
    parser.add_argument("--n", type=int, default=2000, help="目标样本数（样本池规模）")
    parser.add_argument("--no-stratified", dest="stratified", action="store_false",
                        help="关闭按故障类型分层抽样（退回按严重度取前 N）")
    parser.add_argument("--window-min", type=int, default=30, help="BGL 故障窗口长度（分钟）")
    parser.add_argument("--max-lines-per-session", type=int, default=60, help="HDFS 每个 block 保留行数上限")
    parser.add_argument("--max-sessions", type=int, default=0, help="会话/窗口数上限（0=按 n 自动）")
    parser.add_argument("--max-lines", type=int, default=0, help="最多读取行数（0=全量，调试用）")
    parser.add_argument("--full-scan", action="store_true",
                        help="HDFS: 全量扫描所有日志行（按标签预筛目标 block），"
                             "抽样基数覆盖全部 block 而非前 max_sessions 个")
    parser.add_argument("--no-drain", action="store_true", help="禁用 Drain3，改用正则掩码模板")
    parser.add_argument("--sim-th", type=float, default=0.4, help="Drain3 模板相似度阈值")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = Path(args.raw) if args.raw else _default_raw(args.dataset)
    if not raw.exists():
        raise SystemExit(f"[error] 原始日志目录不存在: {raw}")
    files = _iter_log_files(raw)
    if not files:
        raise SystemExit(f"[error] {raw} 下未找到 .log/.log.gz 文件")
    print(f"[{args.dataset.upper()}] 原始日志 {len(files)} 个文件 ← {raw}")

    out = Path(args.out) if args.out else settings.paths.samples_dir / f"{args.dataset}_samples.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    extractor = TemplateExtractor(use_drain=not args.no_drain, sim_th=args.sim_th)
    if args.dataset == "hdfs":
        samples = preprocess_hdfs(raw, args.n, args, extractor)
    else:
        samples = preprocess_bgl(raw, args.n, args, extractor)

    save_samples(samples, out)
    _report(samples, args.dataset, out)

    # 附带保存一份轻量元信息，便于论文记录数据来源与参数
    meta = {
        "dataset": args.dataset, "raw": str(raw), "out": str(out),
        "n": len(samples), "window_min": args.window_min,
        "max_lines_per_session": args.max_lines_per_session,
        "max_lines": args.max_lines, "drain": not args.no_drain, "seed": args.seed,
        "stratified": args.stratified,
        "level_dist": dict(Counter(s.sufficiency_level for s in samples)),
        "fault_type_dist": dict(Counter(s.fault_type for s in samples)),
    }
    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  元信息 → {out.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
