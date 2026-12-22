"""OpenAI 兼容的 LLM 客户端：智谱 / Groq / Gemini / OpenRouter / 硅基流动 / 本地 Ollama 一套代码切换。

只用 requests，不依赖 openai 包。免费额度以各平台控制台为准，模型名可能随时间变化，
在 config.yaml 的 llm 段覆盖即可。
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

PROVIDERS: dict[str, dict] = {
    # 国内可直连、免费：智谱 GLM-4.7-Flash（免费档并发 1）
    "zhipu": {"base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4.7-flash", "env": "ZHIPU_API_KEY",
              "extra": {"thinking": {"type": "disabled"}}},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b", "env": "GROQ_API_KEY", "extra": {}},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-flash-lite-latest",
               "env": "GEMINI_API_KEY", "extra": {}},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": "", "env": "OPENROUTER_API_KEY", "extra": {}},
    "siliconflow": {"base_url": "https://api.siliconflow.cn/v1", "model": "Qwen/Qwen3-8B", "env": "SILICONFLOW_API_KEY", "extra": {}},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3:8b", "env": None, "extra": {}},
}


class LLMError(RuntimeError):
    pass


MIN_RETRY_SEC = 30.0   # 带 timeout 调用时：剩下的时间不到「等待 + 这么多秒」就不再重试（F9）


@dataclass
class LLMClient:
    provider: str = "zhipu"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    min_interval: float = 1.5     # 两次调用之间的最小间隔（秒），保护免费额度
    timeout: float = 300.0        # 深度思考模型单次可能要几十秒到几分钟
    max_retries: int = 4
    extra: dict | None = None     # 额外请求字段，覆盖平台默认（如 thinking、reasoning_effort）
    temperature: float | None = None
    top_p: float | None = None
    session: requests.Session = field(default_factory=requests.Session)
    _last_call: float = 0.0

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"未知 provider: {self.provider}，可选 {list(PROVIDERS)}")
        p = PROVIDERS[self.provider]
        self.base_url = (self.base_url or p["base_url"]).rstrip("/")
        self.model = self.model or p["model"]
        if not self.model:
            raise ValueError(f"{self.provider} 需要在配置里指定 model")
        env = p["env"]
        self.api_key = self.api_key or (os.getenv(env) if env else "ollama")
        if not self.api_key:
            raise ValueError(f"缺少 API key：请设置环境变量 {env}")
        self._extra = dict(p.get("extra", {})) if self.extra is None else dict(self.extra)
        self.last_usage: dict = {}

    def _post(self, payload: dict, timeout: float | None = None) -> requests.Response:
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()
        return self.session.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=self.timeout if timeout is None else timeout,
        )

    def chat(self, system: str, user: str, temperature: float | None = None, json_mode: bool = True,
             timeout: float | None = None) -> str:
        """timeout：这次调用（含重试）总共最多用多少秒（F9 的时间预算）；每次尝试的超时取 min(配置的 timeout, 剩余时间)，
        剩余时间不够时不再重试。None（默认）= 和以前一样，每次尝试用配置的 timeout。"""
        t_end = None if timeout is None else time.monotonic() + float(timeout)

        def left() -> float:
            return float("inf") if t_end is None else t_end - time.monotonic()
        t = temperature if temperature is not None else (self.temperature if self.temperature is not None else 0.0)
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": t,
            **self._extra,
        }
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        delay = 4.0
        for attempt in range(self.max_retries + 1):
            per = self.timeout if t_end is None else max(1.0, min(float(self.timeout), left()))
            try:
                r = self._post(payload, per)
            except (requests.ConnectionError, requests.Timeout) as e:  # 代理切断长连接、网络抖动：重试一次
                if attempt >= min(1, self.max_retries) or left() < delay + MIN_RETRY_SEC:
                    raise LLMError(f"{self.provider} 连接失败：{e.__class__.__name__}") from e
                time.sleep(delay)
                continue
            if r.status_code == 200:
                body = r.json()
                self.last_usage = body.get("usage") or {}
                msg = body["choices"][0]["message"]
                return msg.get("content") or ""
            if r.status_code == 400 and ("response_format" in payload or self._extra):
                # 部分平台不支持 JSON 模式或额外参数：去掉后重试
                payload.pop("response_format", None)
                for k in self._extra:
                    payload.pop(k, None)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                ra = r.headers.get("retry-after")
                wait = float(ra) if ra and ra.replace(".", "").isdigit() else delay
                if left() < wait + MIN_RETRY_SEC:
                    raise LLMError(f"{self.provider} 返回 {r.status_code}，剩余时间不够再重试")
                time.sleep(wait)
                delay *= 2
                continue
            raise LLMError(f"{self.provider} 返回 {r.status_code}: {r.text[:300]}")
        raise LLMError("重试次数用尽")

    def chat_json(self, system: str, user: str, temperature: float | None = None, timeout: float | None = None) -> dict:
        return parse_json_reply(self.chat(system, user, temperature, json_mode=True, timeout=timeout))


def from_config(llm_cfg) -> "LLMClient":
    """按 config.yaml 的 llm 段构造客户端。"""
    g = (lambda k, d=None: getattr(llm_cfg, k, d))
    extra = g("extra_body")
    extra = vars(extra) if extra is not None and not isinstance(extra, dict) else extra
    if extra:
        extra = {k: (vars(v) if hasattr(v, "__dict__") else v) for k, v in extra.items()}
    return LLMClient(provider=g("provider", "zhipu"), model=g("model"), base_url=g("base_url"),
                     min_interval=g("min_interval", 1.5), timeout=g("timeout", 300.0), extra=extra,
                     temperature=g("temperature"), top_p=g("top_p"))


def parse_json_reply(text: str) -> dict:
    """从模型回复中取出 JSON（容忍 ```json 代码块、前后废话、<think> 段落）。"""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip(), flags=re.M)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise LLMError(f"无法解析 JSON: {text[:200]}")
