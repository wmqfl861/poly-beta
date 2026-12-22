"""OpenAI 兼容的大模型客户端（智谱、硅基流动、Gemini、Groq、OpenRouter、Ollama 都能用）。"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import requests

from engpoly.utils.http import session

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> Any:
    """从模型输出里取出 JSON（容忍 ```json 代码块和前后废话）。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise LLMError(f"无法解析 JSON：{text[:200]}")


CODING_PLAN_NOTE = ("正在使用智谱编程套餐（Coding Plan）专用地址。智谱的说明写明编程套餐只限在官方支持的工具里使用，"
                    "自动化脚本调用存在套餐被限制的风险；每篇新闻都会消耗套餐额度。")
_warned_coding = False


class _RateLimited(LLMError):
    def __init__(self, msg: str, wait: float):
        super().__init__(msg)
        self.wait = wait


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", *, temperature: float = 0.0,
                 top_p: float | None = None, json_mode: bool = True, timeout: int = 600, max_tokens: int = 32768,
                 max_retries: int = 2, provider: str = "", extra_body: dict | None = None):
        global _warned_coding
        if not base_url or not model:
            raise LLMError("LLM 未配置：请在 .env 设置 LLM_PROVIDER / LLM_API_KEY（或 LLM_BASE_URL、LLM_MODEL）")
        if "/coding/" in base_url and not _warned_coding:
            log.warning(CODING_PLAN_NOTE)
            _warned_coding = True
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.json_mode = json_mode
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.provider = provider
        self.extra_body = dict(extra_body or {})

    @classmethod
    def from_settings(cls, s: dict) -> "LLMClient":
        return cls(s["base_url"], s["model"], s.get("api_key", ""), temperature=s.get("temperature", 0.0),
                   top_p=s.get("top_p"), json_mode=s.get("json_mode", True), timeout=s.get("timeout", 600),
                   max_tokens=s.get("max_tokens", 32768), max_retries=s.get("max_retries", 2),
                   provider=s.get("provider", ""), extra_body=s.get("extra_body"))

    def chat(self, messages: list[dict], json_mode: bool | None = None, max_tokens: int | None = None) -> str:
        """返回最终回答（message.content）；思考过程在 reasoning_content 里，这里不用。"""
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature,
                                "max_tokens": max_tokens or self.max_tokens}
        if self.top_p is not None:
            body["top_p"] = self.top_p
        optional: list[str] = []
        for k, v in self.extra_body.items():  # 思考开关、思考等级等
            body[k] = v
            optional.append(k)
        if (self.json_mode if json_mode is None else json_mode):
            body["response_format"] = {"type": "json_object"}
            optional.append("response_format")  # 放最后：400 时最先去掉的是 JSON 模式，尽量保住思考设置
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last: Exception | None = None
        attempt = 0
        while True:
            try:
                r = session().post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
                if r.status_code == 400 and optional:
                    dropped = optional.pop()
                    body.pop(dropped, None)
                    log.warning("大模型服务不接受参数 %s（%s），去掉后重试", dropped, r.text[:120])
                    continue
                if r.status_code == 429:  # 限流或套餐额度用完：等久一点
                    wait = 15.0 * (attempt + 1)
                    raise _RateLimited(f"HTTP 429: {r.text[:300]}", wait)
                if r.status_code >= 400:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                return data["choices"][0]["message"]["content"] or ""
            except (requests.RequestException, LLMError, KeyError, ValueError) as exc:
                last = exc
                attempt += 1
                if attempt > self.max_retries:
                    break
                time.sleep(exc.wait if isinstance(exc, _RateLimited) else 2.0 * attempt)
        raise LLMError(f"调用大模型失败：{last}")

    def chat_json(self, system: str, user: str, max_tokens: int | None = None) -> Any:
        """max_tokens 默认用配置值（思考内容也占预算，要留足，否则拿不到最终答案）。"""
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.chat(msgs, max_tokens=max_tokens)
        try:
            return extract_json(text)
        except (LLMError, json.JSONDecodeError):
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Your previous reply was not valid JSON. Reply again with ONLY the JSON object."}]
            return extract_json(self.chat(msgs, max_tokens=max_tokens))
