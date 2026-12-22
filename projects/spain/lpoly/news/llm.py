"""OpenAI 兼容的大模型客户端。

默认用智谱国内站（open.bigmodel.cn）的 glm-5.3-flash，思考等级 reasoning_effort=max：
- 流式读取：思考很长时服务器一直在推送，不会因为几分钟没有完整响应而读超时；
- 智谱错误码分类处理：key 无效 / 欠费 / 模型名错误 → 本次运行停用这家；
  限流 1302 / 过载 1305 / 5xx / 网络错误 → 退避重试，1302 还会自动降低并发；
  内容审核 1301 / 提示词过长 1261 → 只放弃这一条；
- 思考把 max_tokens 用完（finish_reason=length）又没有完整 JSON 时，max_tokens 加倍重试一次；
- 统计 token 用量（含思考 token）并按单价估算费用；
- chat_json_many 并发调用，数据库缓存的读写只在主线程做。

也支持其他提供 /chat/completions 的服务（Groq、Gemini 的 OpenAI 兼容端点、Ollama 等），
在 config 的 llm.providers 里配置；按顺序尝试，前一家不可用时自动换下一家。
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import requests

from ..config import secret

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """大模型调用失败。"""


class ProviderFatal(LLMError):
    """这家服务本次运行不可用（key 无效、欠费、模型名错误……），之后的请求不再尝试它。"""


class ProviderBusy(LLMError):
    """暂时性错误（限流、过载、5xx、网络），退避后可以重试。"""

    def __init__(self, msg: str, code: str | None = None):
        super().__init__(msg)
        self.code = code


class RequestRejected(LLMError):
    """只是这一条请求不行（内容审核、提示词过长），换下一家或跳过。"""


# 智谱业务错误码 → (类别, 说明)。来源：https://docs.bigmodel.cn/cn/api/api-code
ZHIPU_CODES = {
    "1000": ("fatal", "身份验证失败，API key 无效"),
    "1001": ("fatal", "请求头里没有 API key"),
    "1003": ("fatal", "API key 已过期，请重新生成"),
    "1005": ("fatal", "需要二次验证"),
    "1113": ("fatal", "账户欠费或余额不足，请到 bigmodel.cn 充值"),
    "1211": ("fatal", "模型不存在，请检查模型名"),
    "1212": ("fatal", "模型不支持这种调用方式"),
    "1220": ("fatal", "没有该接口的访问权限"),
    "1221": ("fatal", "接口已下线"),
    "1222": ("fatal", "接口不存在"),
    "1311": ("fatal", "当前套餐不包含这个模型"),
    "1302": ("busy", "账户请求频率或并发超限"),
    "1305": ("busy", "模型当前访问量过大"),
    "1200": ("busy", "服务端调用失败"),
    "1230": ("busy", "服务端流程错误"),
    "1234": ("busy", "服务端网络错误"),
    "1301": ("reject", "内容被安全审核拦截"),
    "1261": ("reject", "提示词过长"),
    "1210": ("param", "参数错误"),
    "1213": ("param", "缺少必需参数"),
    "1214": ("param", "参数值无效"),
    "1215": ("param", "两个参数不能同时设置"),
}


def classify_error(status: int, code: str | None) -> tuple[str, str]:
    """返回 (类别, 中文说明)；类别为 fatal / busy / reject / param。status=0 表示流式输出中途报错。"""
    if code in ZHIPU_CODES:
        return ZHIPU_CODES[code]
    if code and code.isdigit() and 1306 <= int(code) <= 1321:
        return "fatal", "套餐额度或权限限制"
    if status in (401, 403):
        return "fatal", "API key 无效或没有权限"
    if status == 404:
        return "fatal", "地址或模型不存在，请检查 base_url 和 model"
    if status == 400:
        return "param", "请求参数被拒绝"
    if status in (0, 408, 429) or status >= 500:
        return "busy", "限流或服务暂时不可用"
    return "fatal", f"HTTP {status}"


def _error_info(r) -> tuple[str | None, str]:
    """从错误响应里取出 (业务错误码, 原始说明)。"""
    try:
        js = r.json()
    except ValueError:
        return None, (r.text or "")[:200]
    err = js.get("error") if isinstance(js, dict) else None
    if isinstance(err, dict):
        code = err.get("code")
        return (str(code) if code not in (None, "") else None), str(err.get("message") or "")[:200]
    return None, json.dumps(js, ensure_ascii=False)[:200]


def extract_json(text: str) -> dict:
    """从模型输出里取出第一个完整 JSON 对象（容忍 ```json 包裹、<think> 段落和前后多余文字）。"""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except ValueError:
                        break
        start = t.find("{", start + 1)
    raise LLMError("模型输出中没有可解析的 JSON")


@dataclass
class CallResult:
    content: str
    finish_reason: str | None
    usage: dict
    reasoning_chars: int
    seconds: float


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_estimated: bool = False
    cached_tokens: int = 0
    seconds: float = 0.0
    cost_cny: float = 0.0


class _Gate:
    """限制同一家服务同时在途的请求数；遇到 1302（并发/频率超限）自动减一路。"""

    def __init__(self, limit: int):
        self.limit = max(1, int(limit))
        self.inflight = 0
        self.cv = threading.Condition()

    def __enter__(self):
        with self.cv:
            while self.inflight >= self.limit:
                self.cv.wait()
            self.inflight += 1
        return self

    def __exit__(self, *exc):
        with self.cv:
            self.inflight -= 1
            self.cv.notify_all()
        return False

    def shrink(self) -> int | None:
        with self.cv:
            if self.limit > 1:
                self.limit -= 1
                return self.limit
        return None


class LLMClient:
    def __init__(self, cfg: dict, store=None):
        self.cfg = cfg
        self.store = store
        self.providers: list[dict] = []
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.last: CallResult | None = None
        for p in cfg.get("providers", []):
            if p.get("enabled") is False:
                continue
            key = secret(p.get("api_key_env"))
            local = "localhost" in p.get("base_url", "") or "127.0.0.1" in p.get("base_url", "")
            if key or (local and p.get("enabled")):
                self.providers.append({
                    **p, "_key": key, "_next": 0.0, "_cool_until": 0.0, "_disabled": None,
                    "_json_ok": True, "_extra_ok": True, "_lock": threading.Lock(),
                    "_gate": _Gate(p.get("concurrency", cfg.get("concurrency", 1))), "_usage": Usage()})
        first = self.providers[0] if self.providers else {}
        self.cache_tag = f"{first.get('model')}|{json.dumps(first.get('extra_body') or {}, sort_keys=True)}"

    # ------------------------------------------------------------------ 状态
    def available(self) -> bool:
        return bool(self.providers)

    def names(self) -> list[str]:
        return [f"{p['name']}:{p['model']}" for p in self.providers]

    def dead_reason(self) -> str | None:
        """所有服务都被停用时返回原因（例如欠费、key 无效），否则 None。"""
        if self.providers and all(p["_disabled"] for p in self.providers):
            return "；".join(p["_disabled"] for p in self.providers)
        return None

    def usage_lines(self) -> list[str]:
        out = []
        for p in self.providers:
            u: Usage = p["_usage"]
            if not u.calls:
                continue
            s = (f"{p['name']}:{p['model']} 调用 {u.calls} 次，输入 {u.prompt_tokens:,} tokens，"
                 f"输出 {u.completion_tokens:,} tokens")
            if u.reasoning_tokens:
                s += f"（其中思考{'约' if u.reasoning_estimated else ''} {u.reasoning_tokens:,}）"
            if p.get("price_cny_per_m"):
                s += f"，约 ¥{u.cost_cny:.2f}"
            s += f"，平均每次 {u.seconds / u.calls:.0f} 秒"
            out.append(s)
        if self.cache_hits:
            out.append(f"缓存命中 {self.cache_hits} 次（不重复花钱）")
        return out

    # ------------------------------------------------------------------ 单次 HTTP 请求
    def _pace(self, p: dict) -> None:
        gap = float(p.get("min_interval_sec") or 0)
        if gap <= 0:
            return
        with p["_lock"]:
            wait = p["_next"] - time.time()
            if wait > 0:
                time.sleep(wait)
            p["_next"] = time.time() + gap

    def _body(self, p: dict, messages: list[dict], max_tokens: int) -> dict:
        body = {"model": p["model"], "messages": messages, "max_tokens": int(max_tokens)}
        temp = p.get("temperature", self.cfg.get("temperature"))
        if temp is not None:
            body["temperature"] = temp
        if p.get("json_mode", self.cfg.get("json_mode", True)) and p["_json_ok"]:
            body["response_format"] = {"type": "json_object"}
        if p.get("extra_body") and p["_extra_ok"]:
            body.update(copy.deepcopy(p["extra_body"]))
        if p.get("stream"):
            body["stream"] = True
        return body

    def _request(self, p: dict, messages: list[dict], max_tokens: int) -> CallResult:
        stream = bool(p.get("stream"))
        headers = {"Content-Type": "application/json"}
        if p["_key"]:
            headers["Authorization"] = f"Bearer {p['_key']}"
        url = p["base_url"].rstrip("/") + "/chat/completions"
        total = float(p.get("timeout_sec", self.cfg.get("timeout_sec", 90)))
        read = float(p.get("read_timeout_sec", 180)) if stream else total
        for _ in range(3):                      # 参数被拒时最多降级两次
            body = self._body(p, messages, max_tokens)
            self._pace(p)
            t0 = time.time()
            try:
                r = requests.post(url, json=body, headers=headers, timeout=(15, read), stream=stream)
            except requests.RequestException as e:
                raise ProviderBusy(f"{p['name']} 网络错误：{type(e).__name__}") from e
            try:
                if r.status_code != 200:
                    code, msg = _error_info(r)
                    kind, what = classify_error(r.status_code, code)
                    detail = (f"{p['name']} HTTP {r.status_code}" + (f" 错误码 {code}" if code else "")
                              + f"：{what}" + (f"（{msg}）" if msg else ""))
                    if kind == "param":
                        if "response_format" in body:
                            p["_json_ok"] = False
                            log.warning("%s 不接受 JSON 模式，去掉 response_format 后重试", p["name"])
                            continue
                        if p.get("extra_body") and p["_extra_ok"]:
                            p["_extra_ok"] = False
                            log.warning("%s 不接受附加参数 %s，去掉后重试", p["name"], list(p["extra_body"]))
                            continue
                        raise ProviderFatal(detail)
                    if kind == "busy":
                        raise ProviderBusy(detail, code)
                    raise (ProviderFatal if kind == "fatal" else RequestRejected)(detail)
                res = self._read_stream(p, r, t0, total) if stream else self._read_json(p, r, t0)
            finally:
                r.close()
            self._account(p, res)
            return res
        raise ProviderFatal(f"{p['name']} 的请求参数一直被拒绝，请检查 config 里的 llm 设置")

    def _read_stream(self, p: dict, r, t0: float, total: float) -> CallResult:
        content: list[str] = []
        other: list[str] = []           # 非 SSE 的行（服务端没按流式返回时用）
        reasoning, finish, usage, saw_data = 0, None, {}, False
        try:
            for raw in r.iter_lines():
                if time.time() - t0 > total:
                    raise ProviderBusy(f"{p['name']} 超过 {total:.0f} 秒仍未完成")
                if not raw:
                    continue
                line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
                if not line.startswith("data:"):
                    if not saw_data and len(other) < 2000:
                        other.append(line)
                    continue
                saw_data = True
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                err = obj.get("error")
                if isinstance(err, dict):
                    code = str(err.get("code")) if err.get("code") not in (None, "") else None
                    kind, what = classify_error(0, code)
                    detail = f"{p['name']} 输出中途报错" + (f" 错误码 {code}" if code else "") + f"：{what}"
                    if kind == "busy":
                        raise ProviderBusy(detail, code)
                    raise (ProviderFatal if kind == "fatal" else RequestRejected)(detail)
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        content.append(d["content"])
                    if d.get("reasoning_content"):
                        reasoning += len(d["reasoning_content"])
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if obj.get("usage"):
                    usage = obj["usage"]
        except requests.RequestException as e:
            raise ProviderBusy(f"{p['name']} 流式读取中断：{type(e).__name__}") from e
        if not saw_data and other:
            try:
                data = json.loads("\n".join(other))
            except ValueError:
                data = None
            if isinstance(data, dict) and data.get("choices"):
                ch = data["choices"][0]
                msg = ch.get("message") or {}
                return CallResult(msg.get("content") or "", ch.get("finish_reason"), data.get("usage") or {},
                                  len(msg.get("reasoning_content") or ""), time.time() - t0)
        return CallResult("".join(content), finish, usage, reasoning, time.time() - t0)

    def _read_json(self, p: dict, r, t0: float) -> CallResult:
        try:
            data = r.json()
            ch = data["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderBusy(f"{p['name']} 返回格式异常") from e
        msg = ch.get("message") or {}
        return CallResult(msg.get("content") or "", ch.get("finish_reason"), data.get("usage") or {},
                          len(msg.get("reasoning_content") or ""), time.time() - t0)

    def _account(self, p: dict, res: CallResult) -> None:
        u = res.usage or {}
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        est = False
        if rt is None and res.reasoning_chars and ct:
            # 没给思考 token 数时，按思考文字和回答文字的长度比例估算
            rt = round(ct * res.reasoning_chars / (res.reasoning_chars + max(len(res.content), 1)))
            est = True
        price = p.get("price_cny_per_m") or {}
        cost = ((pt - cached) * price.get("input", 0) + cached * price.get("cached_input", price.get("input", 0))
                + ct * price.get("output", 0)) / 1e6
        with self._lock:
            us: Usage = p["_usage"]
            us.calls += 1
            us.prompt_tokens += pt
            us.completion_tokens += ct
            us.cached_tokens += cached
            us.reasoning_tokens += int(rt or 0)
            us.reasoning_estimated = us.reasoning_estimated or est
            us.seconds += res.seconds
            us.cost_cny += cost
            self.last = res

    # ------------------------------------------------------------------ 重试与轮换
    def _attempt(self, p: dict, messages: list[dict], retries: int | None = None) -> tuple[dict, CallResult]:
        """在同一家服务上完成一次请求：限流退避、思考截断加倍 max_tokens、JSON 不合法重试一次。"""
        if retries is None:
            retries = int(p.get("retries", self.cfg.get("retries", 4)))
        backoff = list(p.get("backoff_sec", self.cfg.get("backoff_sec", [5, 15, 30, 60]))) or [5]
        max_tokens = int(p.get("max_tokens", self.cfg.get("max_tokens", 2500)))
        cap = int(p.get("max_tokens_cap", max_tokens))
        busy, grown, reparse = 0, False, False
        while True:
            try:
                with p["_gate"]:
                    res = self._request(p, messages, max_tokens)
                if res.finish_reason == "network_error":
                    raise ProviderBusy(f"{p['name']} 推理中断（network_error）")
            except ProviderBusy as e:
                if e.code == "1302":
                    n = p["_gate"].shrink()
                    if n:
                        log.warning("%s 提示请求过于频繁（1302），并发自动降到 %d 路", p["name"], n)
                if busy >= retries:
                    raise
                wait = backoff[min(busy, len(backoff) - 1)]
                busy += 1
                log.warning("%s；%s 秒后重试（%d/%d）", e, wait, busy, retries)
                time.sleep(wait)
                continue
            if res.finish_reason == "sensitive":
                raise RequestRejected(f"{p['name']}：内容被安全审核拦截")
            try:
                return extract_json(res.content), res
            except LLMError:
                if res.finish_reason == "length" and not grown and max_tokens < cap:
                    max_tokens, grown = min(cap, max_tokens * 2), True
                    log.warning("%s 的思考用完了 max_tokens，加到 %d 再试一次", p["name"], max_tokens)
                    continue
                if not reparse and res.finish_reason != "length":
                    reparse = True
                    log.warning("%s 输出不是合法 JSON，重试一次", p["name"])
                    continue
                hint = "（输出被 max_tokens 截断，可在 config.yaml 调大 llm.providers 里的 max_tokens）" \
                    if res.finish_reason == "length" else ""
                raise LLMError(f"{p['name']} 输出不是合法 JSON{hint}")

    def _complete(self, system: str, user: str) -> tuple[dict, str]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        notes: dict[str, str] = {}             # 每家服务最近一次失败的原因
        rejected: set[str] = set()             # 已经明确处理不了这一条的服务，后面几轮不再试
        for _round in range(3):
            waits = []
            for p in self.providers:
                if p["_disabled"]:
                    notes[p["name"]] = p["_disabled"]
                    continue
                if p["name"] in rejected:
                    continue
                cool = p["_cool_until"] - time.time()
                if cool > 0:
                    waits.append(cool)
                    notes.setdefault(p["name"], f"{p['name']} 暂停中")
                    continue
                try:
                    obj, _ = self._attempt(p, messages)
                    return obj, f"{p['name']}:{p['model']}"
                except ProviderFatal as e:
                    if not p["_disabled"]:
                        log.error("%s —— 本次运行不再使用 %s", e, p["name"])
                    p["_disabled"] = str(e)
                    notes[p["name"]] = str(e)
                except ProviderBusy as e:
                    p["_cool_until"] = time.time() + 30
                    waits.append(30.0)
                    notes[p["name"]] = str(e)
                    log.warning("%s 暂时不可用：%s", p["name"], e)
                except LLMError as e:          # 内容审核、JSON 不合法：只是这一条不行
                    rejected.add(p["name"])
                    notes[p["name"]] = str(e)
                    log.warning("%s 处理这一条失败：%s", p["name"], e)
            if not waits:
                break
            time.sleep(min(waits))             # 可用的服务都在暂停中：等一等再来一轮
        raise LLMError("所有大模型都失败：" + " | ".join(notes.values()))

    # ------------------------------------------------------------------ 缓存与对外接口
    def _cache_key(self, system: str, user: str) -> str:
        return hashlib.sha1((self.cache_tag + "\n" + system + "\n" + user).encode("utf-8")).hexdigest()

    def _cache_get(self, system: str, user: str):
        if self.store is None:
            return None
        hit = self.store.llm_get(self._cache_key(system, user))
        if not hit:
            return None
        obj = json.loads(hit)
        self.cache_hits += 1
        return obj["json"], obj["model"]

    def _cache_put(self, system: str, user: str, obj: dict, model: str) -> None:
        if self.store is not None:
            self.store.llm_put(self._cache_key(system, user),
                               json.dumps({"json": obj, "model": model}, ensure_ascii=False), model)

    def chat_json(self, system: str, user: str, cache: bool = True) -> tuple[dict, str]:
        if not self.providers:
            raise LLMError("没有可用的大模型：请在 .env 里设置至少一个 API key（见 README）")
        if cache:
            hit = self._cache_get(system, user)
            if hit:
                return hit
        obj, model = self._complete(system, user)
        if cache:
            self._cache_put(system, user, obj, model)
        return obj, model

    def chat_json_many(self, reqs: list[tuple[str, str]], cache: bool = True) -> list[tuple]:
        """并发处理多条请求，按输入顺序返回 [(json 或 None, 模型名 或 None, 错误 或 None)]。"""
        if not self.providers:
            raise LLMError("没有可用的大模型：请在 .env 里设置至少一个 API key（见 README）")
        results: list = [None] * len(reqs)
        todo = []
        for i, (s, u) in enumerate(reqs):
            hit = self._cache_get(s, u) if cache else None
            if hit:
                results[i] = (hit[0], hit[1], None)
            else:
                todo.append(i)
        if not todo:
            return results
        workers = max(1, min(int(self.cfg.get("concurrency", 1)), len(todo)))
        t0, done = time.time(), 0
        step = max(1, len(todo) // 10)
        log.info("大模型处理 %d 条请求（并发 %d 路，缓存命中 %d 条）……", len(todo), workers, len(reqs) - len(todo))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(self._complete, *reqs[i]): i for i in todo}
            for f in as_completed(futs):
                i = futs[f]
                try:
                    obj, model = f.result()
                    results[i] = (obj, model, None)
                    if cache:
                        self._cache_put(*reqs[i], obj, model)
                except LLMError as e:
                    results[i] = (None, None, e)
                done += 1
                if done % step == 0 or done == len(todo):
                    log.info("大模型进度 %d/%d，已用 %.0f 秒", done, len(todo), time.time() - t0)
        return results

    def probe(self, name: str | None = None) -> list[dict]:
        """逐家实测（doctor 用）：不走缓存，返回每家的结果、耗时和 token 用量。"""
        out = []
        messages = [{"role": "system", "content": "Reply with JSON only."},
                    {"role": "user", "content": 'Return {"ok": true}'}]
        for p in self.providers:
            if name and p["name"] != name:
                continue
            row = {"name": p["name"], "model": p["model"], "base_url": p["base_url"],
                   "extra": p.get("extra_body") or {}, "stream": bool(p.get("stream"))}
            before = copy.copy(p["_usage"])
            try:
                obj, res = self._attempt(p, messages, retries=1)
                u = p["_usage"]
                row.update(ok=True, json=obj, seconds=res.seconds, finish=res.finish_reason,
                           prompt_tokens=u.prompt_tokens - before.prompt_tokens,
                           completion_tokens=u.completion_tokens - before.completion_tokens,
                           reasoning_tokens=u.reasoning_tokens - before.reasoning_tokens,
                           reasoning_estimated=u.reasoning_estimated, cost=u.cost_cny - before.cost_cny)
            except LLMError as e:
                row.update(ok=False, error=str(e))
            out.append(row)
        return out
