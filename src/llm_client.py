"""统一 LLM 客户端（模块 T7）：OpenAI 兼容 Chat Completions 封装。

适配所有提供 OpenAI 兼容端点的推理后端：
  - vLLM（AutoDL/本地）：base_url = http://<host>:8000/v1
  - Ollama：base_url = http://localhost:11434/v1
  - 任意 OpenAI 兼容网关

接口极简（chat + extract_json），仅依赖 requests，便于无 LLM 环境下
用 mock 单测验证调用链路。所有调用失败抛 LLMError，由调用方决定
回退策略（如 builder 回退 rule_based_relation）。
"""
from __future__ import annotations

import json
from typing import Any

import requests

from config.settings import settings


class LLMError(RuntimeError):
    """LLM 调用失败（网络 / 超时 / 非 200 / 响应格式异常）。"""


def chat(messages: list[dict[str, str]], *,
         temperature: float | None = None,
         max_tokens: int | None = None,
         json_mode: bool = False,
         timeout: int | None = None) -> str:
    """调用 Chat Completions，返回助手回复文本。

    json_mode=True 时传 response_format={"type": "json_object"}
    （vLLM >=0.6 / OpenAI 支持；不支持的后端会忽略或报错，调用方可
    捕获 LLMError 后去掉 json_mode 重试或走 extract_json 容错解析）。
    """
    cfg = settings.llm
    body: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature if temperature is None else temperature,
        "max_tokens": cfg.max_tokens if max_tokens is None else max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    try:
        resp = requests.post(url, json=body, headers=headers,
                             timeout=timeout or cfg.request_timeout)
    except requests.RequestException as e:
        raise LLMError(f"LLM 请求失败: {e}") from e
    if resp.status_code != 200:
        raise LLMError(f"LLM 返回 {resp.status_code}: {resp.text[:200]}")
    try:
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError) as e:
        raise LLMError(f"LLM 响应格式异常: {e}") from e


def extract_json(text: str) -> dict:
    """从容错解析 LLM 输出中的 JSON 对象。

    处理三类常见污染：```json 围栏、前后杂文本、多个对象（取第一个
    平衡块）。解析失败抛 LLMError。
    """
    text = text.strip()
    # 1) 剥离 markdown 围栏
    if "```" in text:
        for seg in text.split("```"):
            seg = seg.strip()
            if seg.startswith("json"):
                seg = seg[4:].strip()
            if seg.startswith("{"):
                text = seg
                break
    # 2) 定位第一个平衡的 {..} 块（忽略字符串内的花括号）
    start = text.find("{")
    if start < 0:
        raise LLMError("LLM 输出中未找到 JSON 对象")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError as e:
                        raise LLMError(f"JSON 解析失败: {e}") from e
    raise LLMError("JSON 对象不闭合")


def is_reachable(timeout: float = 2.0) -> bool:
    """探测服务是否可达（GET {base_url}/models）。"""
    cfg = settings.llm
    try:
        headers = {}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        r = requests.get(cfg.base_url.rstrip("/") + "/models",
                         headers=headers, timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False
