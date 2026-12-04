"""工具定义：日志查询、指标查询、RAG 检索、知识库查询等。

每个工具接收参数返回结构化证据。Demo 模式下工具用合成数据响应，
无需真实日志数据集即可跑通全链路。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable

from src.evidence_graph.models import EvidenceSource, EvidenceType


@dataclass
class Tool:
    name: str
    description: str
    fault_types: list[str]      # 适用的故障类型
    func: Callable[..., list[dict[str, Any]]]

    def __call__(self, **kwargs) -> list[dict[str, Any]]:
        return self.func(**kwargs)


# ---------- 合成数据生成器（demo 用） ----------
_SYNTH_LOGS = {
    "memory": [
        "kernel: Out of memory: Killed process 1234 (java) total-vm:8GB",
        "java: ERROR GC overhead limit exceeded in service order-service",
        "node: WARN Memory usage 92% exceeds threshold 85%",
    ],
    "network": [
        "network: ERROR Connection timed out to 10.0.0.5:3306",
        "proxy: WARN upstream timeout, retrying request to db-master",
        "tcp: FATAL connection refused by peer 10.0.0.12:6379",
    ],
    "disk": [
        "disk: ERROR No space left on device /dev/sda1",
        "fs: WARN inode usage 95% on /var/log",
        "system: FATAL disk I/O error writing to /data/db",
    ],
    "cpu": [
        "cpu: WARN load average 16.5 exceeds core count 8",
        "scheduler: ERROR task timeout, cpu starved by process 8891",
        "java: ERROR thread deadlock detected in pool-1-thread-3",
    ],
    "config": [
        "config: ERROR invalid port number in application.yml line 42",
        "boot: FATAL bean creation failed, missing required property db.url",
        "deploy: WARN configuration mismatch between staging and prod",
    ],
}

_SYNTH_METRICS = {
    "memory": [{"metric": "mem_usage", "value": 0.94, "ts": time.time()}],
    "network": [{"metric": "latency_ms", "value": 3200, "ts": time.time()}],
    "disk": [{"metric": "disk_full_pct", "value": 0.99, "ts": time.time()}],
    "cpu": [{"metric": "load_avg", "value": 16.5, "ts": time.time()}],
    "config": [{"metric": "health_check", "value": 0, "ts": time.time()}],
}


def _log_tool(fault_type: str = "memory", query: str = "") -> list[dict]:
    rng = random.Random(hash(query + fault_type) & 0xFFFFFFFF)
    logs = _SYNTH_LOGS.get(fault_type, _SYNTH_LOGS["memory"])
    chosen = rng.sample(logs, k=min(3, len(logs)))
    return [{
        "source": EvidenceSource.RAW_LOG.value,
        "e_type": EvidenceType.DIRECT_SYMPTOM.value,
        "content": c,
        "timestamp": time.time() - rng.randint(0, 3600),
    } for c in chosen]


def _metric_tool(fault_type: str = "memory", query: str = "") -> list[dict]:
    return [{
        "source": EvidenceSource.METRIC.value,
        "e_type": EvidenceType.PATHOGENIC_FACTOR.value,
        "content": f"metric={m['metric']} value={m['value']}",
        "timestamp": m["ts"],
        "raw": m,
    } for m in _SYNTH_METRICS.get(fault_type, _SYNTH_METRICS["memory"])]


def _rag_tool(fault_type: str = "memory", query: str = "") -> list[dict]:
    cases = {
        "memory": "历史案例 HIST-2024-08: OOM 由内存泄漏导致，根因为 order-service 未关闭的 PreparedStatement 累积",
        "network": "历史案例 HIST-2024-11: 数据库连接池耗尽，根因为 max-pool-size 配置过低",
        "disk": "历史案例 HIST-2024-03: 日志盘打满，根因为 log rotation 未启用",
        "cpu": "历史案例 HIST-2024-09: 死锁导致 CPU 飙升，根因为锁顺序不一致",
        "config": "历史案例 HIST-2024-05: 启动失败，根因为环境变量 DB_URL 缺失",
    }
    return [{
        "source": EvidenceSource.RAG_CASE.value,
        "e_type": EvidenceType.HISTORICAL_PRECEDENT.value,
        "content": cases.get(fault_type, cases["memory"]),
        "timestamp": time.time() - 86400,
    }]


def _kb_tool(fault_type: str = "memory", query: str = "") -> list[dict]:
    kb = {
        "memory": "知识库：OOM 常见根因包括内存泄漏、堆配置不足、大对象分配。检查 GC 日志与堆 dump。",
        "network": "知识库：连接超时常见根因包括网络分区、防火墙、连接池耗尽、对端服务不可用。",
        "disk": "知识库：磁盘打满常见根因包括日志未轮转、大文件堆积、inode 耗尽、业务数据未清理。",
        "cpu": "知识库：CPU 飙升常见根因包括死锁、热循环、GC 频繁、线程池配置不当。",
        "config": "知识库：配置错误常见根因包括环境变量缺失、端口冲突、依赖版本不兼容、配置覆盖。",
    }
    return [{
        "source": EvidenceSource.TOOL_OUTPUT.value,
        "e_type": EvidenceType.CONTEXT_INFO.value,
        "content": kb.get(fault_type, kb["memory"]),
        "timestamp": time.time(),
    }]


def build_default_tools() -> dict[str, Tool]:
    return {
        "query_log": Tool("query_log", "查询故障时段日志", ["memory", "network", "disk", "cpu", "config"], _log_tool),
        "query_metric": Tool("query_metric", "查询系统指标时序", ["memory", "network", "disk", "cpu"], _metric_tool),
        "rag_search": Tool("rag_search", "检索历史故障案例", ["memory", "network", "disk", "cpu", "config"], _rag_tool),
        "kb_lookup": Tool("kb_lookup", "查询运维知识库", ["memory", "network", "disk", "cpu", "config"], _kb_tool),
    }
