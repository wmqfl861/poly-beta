"""免费 LLM 路由：OpenAI 兼容接口，按顺序回退，带节流与本地缓存。

各平台免费额度与模型名会变，下面的 model 只是占位，请以各自控制台为准：
- 智谱 BigModel（国内直连，免费 Flash 系列，免费档并发低）
- 硅基流动 SiliconFlow（国内直连，部分开源模型免费）
- Google Gemini（Flash / Flash-Lite 有免费档；免费档数据可能被用于改进产品）
- Groq（免费档按模型限额）
- 本地 Ollama（完全免费，需要显卡）
注意：本文件未在联网环境中测试，首次使用请先用一两篇文章手动验证。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from .prompts import build_messages
from .schema import ArticleExtraction, parse_extraction


@dataclass
class Provider:
    name: str
    base_url: str
    model: str
    api_key_env: str | None
    rpm: int = 10
    json_mode: bool = True
    extra: dict | None = None  # 平台特有参数（如智谱关闭“思考”以降低延迟）


DEFAULT_PROVIDERS = [
    # 主力：glm-5.3-flash，思考不能关闭，思考深度用 reasoning_effort 控制（max 为默认、也是最深）。
    # 思考内容放在 reasoning_content，会占输出 token，所以 max_tokens 给足。
    Provider("zhipu", "https://open.bigmodel.cn/api/paas/v4", os.getenv("ZHIPU_MODEL", "glm-5.3-flash"), "ZHIPU_API_KEY", rpm=20,
             extra={"thinking": {"type": "enabled"}, "reasoning_effort": os.getenv("ZHIPU_REASONING_EFFORT", "max"),
                    "max_tokens": int(os.getenv("ZHIPU_MAX_TOKENS", "16384"))}),
    # 只在主力报错（限流、超时）时使用
    Provider("zhipu-backup", "https://open.bigmodel.cn/api/paas/v4", os.getenv("ZHIPU_BACKUP_MODEL", "glm-4-flash-250414"),
             "ZHIPU_API_KEY", rpm=20),
    Provider("siliconflow", "https://api.siliconflow.cn/v1", os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen3-8B"), "SILICONFLOW_API_KEY", rpm=20),
    Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"), "GEMINI_API_KEY", rpm=10),
    Provider("groq", "https://api.groq.com/openai/v1", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), "GROQ_API_KEY", rpm=20),
    Provider("ollama", "http://localhost:11434/v1", os.getenv("OLLAMA_MODEL", "qwen3:8b"), None, rpm=60, json_mode=True),
]

Transport = Callable[[str, dict, dict, float], dict]


def _requests_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code == 429 or r.status_code >= 500:
        raise RuntimeError(f"retryable {r.status_code}")
    r.raise_for_status()
    return r.json()


class LLMRouter:
    def __init__(
        self,
        providers: list[Provider] | None = None,
        cache_path: str | Path = "llm_cache.json",
        transport: Transport | None = None,
        timeout: float = 600.0,  # 最深思考时单次常要 1–3 分钟，并发时更久
        strict: bool = False,
    ) -> None:
        # strict：只用第一个平台（主力模型），被限流或超时就退避重试，不换备用模型。
        # 回测要求每次调用都是同一个模型，否则结果混进了别的模型；实盘更看重速度，默认允许换平台。
        self.strict = strict
        self.providers = [p for p in (providers or DEFAULT_PROVIDERS) if p.api_key_env is None or os.getenv(p.api_key_env)]
        self.transport = transport or _requests_transport
        self.timeout = timeout
        self.cache_path = Path(cache_path)
        self.cache = self._load_disk()
        self._last_call: dict[str, float] = {}
        self._cooldown: dict[str, float] = {}  # 被限流的平台暂停到这个时间点
        self._lock = threading.Lock()  # 允许多线程并发调用（缓存写入加锁）
        self.cooldown_seconds = 60.0

    def _load_disk(self) -> dict:
        """读缓存文件；另一个进程正写到一半时读不全，稍等再读。"""
        for _ in range(5):
            if not self.cache_path.exists():
                return {}
            try:
                return json.loads(self.cache_path.read_text("utf-8"))
            except ValueError:
                time.sleep(0.5)
        return {}

    def _store(self, key: str, entry: dict) -> None:
        """写一条缓存。几个进程（回测、定时实盘）可能共用一个缓存文件：
        加文件锁，先读回磁盘上的最新内容合并，再整体原子替换，谁也不会冲掉别人的结果。"""
        with self._lock:
            self.cache[key] = entry
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            lock = open(self.cache_path.with_name(self.cache_path.name + ".lock"), "w")
            try:
                try:
                    import fcntl

                    fcntl.flock(lock, fcntl.LOCK_EX)
                except ImportError:  # Windows 没有 fcntl：只靠原子替换
                    pass
                disk = self._load_disk()
                disk.update(self.cache)
                self.cache = disk
                tmp = self.cache_path.with_name(f"{self.cache_path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(disk, ensure_ascii=False), "utf-8")
                os.replace(tmp, self.cache_path)
            finally:
                lock.close()  # 关闭文件即释放锁

    CACHE_VERSION = "2"  # 抽取格式或提示词变了就改，旧缓存自动失效

    @classmethod
    def article_key(cls, article: dict) -> str:
        raw = (cls.CACHE_VERSION + "|" + article.get("url", "") + "|" + article.get("title", "") + "|"
               + (article.get("text") or article.get("summary", "")))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _throttle(self, p: Provider) -> None:
        with self._lock:
            nxt = max(time.time(), self._last_call.get(p.name, 0.0) + 60.0 / max(p.rpm, 1))
            self._last_call[p.name] = nxt
        if nxt > time.time():
            time.sleep(nxt - time.time())

    def _call(self, p: Provider, messages: list[dict], longer: bool = False, timeout: float | None = None) -> str:
        """longer：上一次输出被截断（最深思考把 max_tokens 用光了），这次把上限翻倍（最多 32768）。
        timeout：这一次最多等多久（默认 self.timeout）。"""
        headers = {"Content-Type": "application/json"}
        if p.api_key_env:
            headers["Authorization"] = f"Bearer {os.getenv(p.api_key_env, '')}"
        payload = {"model": p.model, "messages": messages, "temperature": 0, **(p.extra or {})}
        if longer and payload.get("max_tokens"):
            payload["max_tokens"] = min(32768, int(payload["max_tokens"]) * 2)
        if p.json_mode:
            payload["response_format"] = {"type": "json_object"}
        self._throttle(p)
        data = self.transport(p.base_url.rstrip("/") + "/chat/completions", headers, payload,
                              self.timeout if timeout is None else min(timeout, self.timeout))
        return data["choices"][0]["message"]["content"]

    def call_json(self, messages: list[dict], parse, key: str) -> tuple[object | None, str | None]:
        """通用：按平台顺序调用、解析（parse 返回 None 表示不合格式）、缓存。返回 (结果, 平台名)。"""
        with self._lock:
            hit = self.cache.get(key)
        if hit is not None:
            return parse(json.dumps(hit["result"], ensure_ascii=False)), hit["provider"]
        if self.strict:
            return self._call_strict(messages, parse, key)
        for p in self.providers:
            if self._cooldown.get(p.name, 0.0) > time.time():
                continue
            bad_output = 0
            for attempt in range(3):
                try:
                    parsed = parse(self._call(p, messages, longer=bad_output > 0))
                except Exception as e:  # noqa: BLE001 —— 任意错误都重试一次再切换平台
                    if "retryable" in str(e):
                        if attempt == 0:
                            time.sleep(5.0)
                            continue
                        self._cooldown[p.name] = time.time() + self.cooldown_seconds
                    break
                if parsed is not None:
                    self._store(key, {"provider": p.name, "result": parsed.model_dump(mode="json")})
                    return parsed, p.name
                bad_output += 1  # 输出不合格式（多半被截断）：同一平台放宽长度再试一次
                if bad_output >= 2:
                    break
        return None, None

    def call_json_primary(self, messages: list[dict], parse, key: str, attempts: int = 2,
                          deadline_s: float | None = 600.0) -> tuple[object | None, str | None]:
        """只用主力模型（第一个平台），最多 attempts 次、总时限 deadline_s 秒（v2 按队量化用）。
        缓存命中只认主力模型的结果（以前备用模型存下的结果不用）；失败时返回 (None, None)，不换备用模型、也不写缓存。"""
        if not self.providers:
            return None, None
        p = self.providers[0]
        with self._lock:
            hit = self.cache.get(key)
        if hit is not None and hit.get("provider") == p.name:
            return parse(json.dumps(hit["result"], ensure_ascii=False)), hit["provider"]
        t_end = None if deadline_s is None else time.time() + deadline_s
        bad_output = 0
        for attempt in range(attempts):
            # 每次请求只等剩下的时间：以前每次都等满 self.timeout，600 秒的总时限最长会拖到近 1200 秒
            left = None if t_end is None else t_end - time.time()
            if left is not None and left <= 0:
                break
            try:
                parsed = parse(self._call(p, messages, longer=bad_output > 0, timeout=left))
            except Exception:  # noqa: BLE001
                if attempt < attempts - 1:
                    time.sleep(5.0)
                continue
            if parsed is not None:
                self._store(key, {"provider": p.name, "result": parsed.model_dump(mode="json")})
                return parsed, p.name
            bad_output += 1
        return None, None

    def _call_strict(self, messages: list[dict], parse, key: str, attempts: int = 6) -> tuple[object | None, str | None]:
        """只用主力模型：限流 / 超时 / 网络错误按 15、30、60、120 秒退避重试；
        输出不合格式（多半是思考用光了 max_tokens、JSON 被截断）就把上限翻倍再试一次。"""
        p = self.providers[0]
        bad_output = 0
        for attempt in range(attempts):
            try:
                parsed = parse(self._call(p, messages, longer=bad_output > 0))
            except Exception:  # noqa: BLE001
                time.sleep(min(120.0, 15.0 * 2 ** attempt))
                continue
            if parsed is not None:
                self._store(key, {"provider": p.name, "result": parsed.model_dump(mode="json")})
                return parsed, p.name
            bad_output += 1
            if bad_output >= 2:
                break
        return None, None

    def extract(self, article: dict) -> tuple[ArticleExtraction | None, str | None]:
        """返回 (抽取结果, 使用的平台)。全部失败时返回 (None, None)。"""
        key = self.article_key(article)
        if key in self.cache:
            hit = self.cache[key]
            return ArticleExtraction.model_validate(hit["result"]), hit["provider"]
        messages = build_messages(article)
        for p in self.providers:
            if self._cooldown.get(p.name, 0.0) > time.time():
                continue
            try:
                parsed = parse_extraction(self._call(p, messages))
            except Exception as e:  # noqa: BLE001 —— 任意错误都切换到下一个平台
                if "retryable" in str(e):
                    self._cooldown[p.name] = time.time() + self.cooldown_seconds
                continue
            if parsed is not None:
                self._store(key, {"provider": p.name, "result": parsed.model_dump(mode="json")})
                return parsed, p.name
        return None, None
