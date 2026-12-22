"""OpenAI 兼容的大模型客户端（智谱 GLM、Gemini、OpenRouter、Groq、本地 Ollama 等都可用）。

只依赖 requests。要求模型输出 JSON；若服务端不支持 response_format，会自动去掉后重试。
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time

import requests

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def extract_json(text: str):
    """从模型输出中取出第一个完整的 JSON 对象（容忍 ```json 代码块和前后废话）。"""
    if text is None:
        raise LLMError("empty response")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for k in range(start, len(t)):
            ch = t[k]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start : k + 1])
                    except ValueError:
                        break
        start = t.find("{", start + 1)
    raise LLMError(f"no JSON object in response: {t[:200]}")


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, json_mode: bool = True,
                 temperature: float | None = None, timeout: int = 300, max_retries: int = 3,
                 min_interval_seconds: float = 0.0, extra_body: dict | None = None,
                 extra_headers: dict | None = None, max_tokens: int | None = None, session=None):
        if not base_url or not model:
            raise ValueError("LLM base_url / model 未配置（config.yaml → llm）")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.json_mode = json_mode
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.min_interval = min_interval_seconds
        self.extra_body = extra_body or {}
        self.extra_headers = extra_headers or {}
        self._session = session
        self._local = threading.local()
        self._lock = threading.Lock()
        self.deadline: float | None = None  # time.monotonic() 时刻：过了就不再发新请求/不再重试（定时扫描要准时）
        self._last = 0.0
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    @property
    def s(self):
        """每个线程一个 Session（requests.Session 不保证线程安全）；测试时可注入假 session。"""
        if self._session is not None:
            return self._session
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def _post(self, body: dict) -> requests.Response:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with self._lock:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.calls += 1
        timeout = self.timeout
        if self.deadline is not None:
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise LLMError("time budget exhausted")
            timeout = max(5.0, min(float(timeout), left))
        return self.s.post(self.url, json=body, headers=headers, timeout=timeout)

    def chat_json(self, system: str, user: str) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            **self.extra_body,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        delay = 2.0
        last_err = None
        for attempt in range(self.max_retries + 1):
            if attempt and self.deadline is not None and time.monotonic() + delay > self.deadline:
                break  # 超出时间预算就不再重试：文章不标记为已处理，下一轮再读
            try:
                r = self._post(body)
            except requests.RequestException as e:
                last_err = e
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 400 and "response_format" in body and "response_format" in r.text:
                log.info("server rejected response_format; retrying without it")
                body.pop("response_format")
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
            try:
                msg = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                raise LLMError(f"unexpected response shape: {str(data)[:300]}")
            usage = data.get("usage") or {}
            with self._lock:
                self.tokens_in += int(usage.get("prompt_tokens") or 0)
                self.tokens_out += int(usage.get("completion_tokens") or 0)
            # 思考模型：reasoning_content 是思考过程，只解析最终的 content
            return extract_json(msg.get("content") or "")
        raise LLMError(f"LLM failed after retries: {last_err}")
