"""大模型客户端：智谱 glm-5.3-flash 请求格式、错误码、重试、并发与缓存（全部用假 HTTP，不联网）。"""
import copy
import json
import random
import threading
import time

import pytest

import lpoly.news.llm as llm_mod
from lpoly.config import DEFAULTS, PROJECT_ROOT, find_dotenv, merge_providers
from lpoly.news.extract import Extractor
from lpoly.news.llm import LLMClient, LLMError, extract_json
from lpoly.news.sources import Article
from lpoly.storage import Store
from lpoly.teams import TeamRegistry


class FakeResp:
    def __init__(self, status=200, body=None, sse=None):
        self.status_code = status
        self._body = body
        self._sse = sse or []
        self.text = json.dumps(body, ensure_ascii=False) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body

    def iter_lines(self):
        for line in self._sse:
            yield line.encode("utf-8")

    def close(self):
        pass


def sse(reasoning=(), content=(), finish="stop", usage=None, error=None):
    lines = []
    if error:
        lines += ["data: " + json.dumps({"error": error}), ""]
    for r in reasoning:
        lines += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": r}}]}, ensure_ascii=False), ""]
    for c in content:
        lines += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": c}}]}, ensure_ascii=False), ""]
    last = {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    if usage:
        last["usage"] = usage
    return lines + ["data: " + json.dumps(last), "", "data: [DONE]", ""]


OK = sse(["先看看文章……"], ['{"facts": [], ', '"team_events": []}'],
         usage={"prompt_tokens": 1000, "completion_tokens": 3000, "completion_tokens_details": {"reasoning_tokens": 2800}})


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("ZHIPU_API_KEY", "abc.def")
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    return copy.deepcopy(DEFAULTS["llm"])


def install(monkeypatch, responses):
    """按顺序返回 responses（最后一个重复使用），记录每次请求。"""
    calls = []
    lock = threading.Lock()

    def fake_post(url, json=None, headers=None, timeout=None, stream=False):
        with lock:
            calls.append({"url": url, "body": json, "headers": headers, "timeout": timeout, "stream": stream})
            r = responses[min(len(calls) - 1, len(responses) - 1)]
        return r(json) if callable(r) else r

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    return calls


def test_zhipu_defaults_request_body(cfg, monkeypatch):
    calls = install(monkeypatch, [FakeResp(sse=OK)])
    client = LLMClient(cfg)
    assert client.names() == ["zhipu:glm-5.3-flash"]          # 免费备用默认关闭，其他家没有 key
    obj, model = client.chat_json("sys", "user", cache=False)
    assert obj == {"facts": [], "team_events": []} and model == "zhipu:glm-5.3-flash"
    c = calls[0]
    assert c["url"] == "https://open.bigmodel.cn/api/paas/v4/chat/completions"   # 国内站
    assert c["headers"]["Authorization"] == "Bearer abc.def"
    b = c["body"]
    assert b["model"] == "glm-5.3-flash" and b["reasoning_effort"] == "max"
    assert b["thinking"] == {"type": "enabled"} and b["stream"] is True and c["stream"] is True
    assert b["response_format"] == {"type": "json_object"}
    assert b["temperature"] == 1.0 and b["max_tokens"] == 32768
    lines = client.usage_lines()
    assert "思考 2,800" in lines[0] and "¥0.01" in lines[0]       # (1000×0.8 + 3000×2.8) / 1e6 ≈ 0.0092 元


def test_balance_error_disables_provider(cfg, monkeypatch):
    calls = install(monkeypatch, [FakeResp(429, {"error": {"code": "1113", "message": "余额不足或无可用资源包,请充值。"}})])
    client = LLMClient(cfg)
    with pytest.raises(LLMError) as ei:
        client.chat_json("s", "u", cache=False)
    assert "1113" in str(ei.value) and "充值" in str(ei.value)
    assert client.dead_reason() and len(calls) == 1
    with pytest.raises(LLMError):
        client.chat_json("s", "u2", cache=False)
    assert len(calls) == 1                                        # 停用后不再请求


def test_invalid_key_is_fatal(cfg, monkeypatch):
    install(monkeypatch, [FakeResp(401, {"error": {"code": "1000", "message": "身份验证失败。"}})])
    client = LLMClient(cfg)
    with pytest.raises(LLMError) as ei:
        client.chat_json("s", "u", cache=False)
    assert "API key 无效" in str(ei.value)


def test_rate_limit_backoff_shrinks_concurrency(cfg, monkeypatch):
    busy = FakeResp(429, {"error": {"code": "1302", "message": "您的账户已达到速率限制"}})
    calls = install(monkeypatch, [busy, busy, FakeResp(sse=OK)])
    client = LLMClient(cfg)
    obj, _ = client.chat_json("s", "u", cache=False)
    assert obj["facts"] == [] and len(calls) == 3
    assert client.providers[0]["_gate"].limit == 1                # 3 路 → 两次 1302 → 1 路


def test_midstream_overload_retries(cfg, monkeypatch):
    calls = install(monkeypatch, [FakeResp(sse=sse(error={"code": "1305", "message": "访问量过大"})), FakeResp(sse=OK)])
    obj, _ = LLMClient(cfg).chat_json("s", "u", cache=False)
    assert obj["team_events"] == [] and len(calls) == 2


def test_truncated_thinking_doubles_max_tokens(cfg, monkeypatch):
    calls = install(monkeypatch, [FakeResp(sse=sse(["想" * 50], [], finish="length")), FakeResp(sse=OK)])
    obj, _ = LLMClient(cfg).chat_json("s", "u", cache=False)
    assert obj["facts"] == []
    assert calls[0]["body"]["max_tokens"] == 32768 and calls[1]["body"]["max_tokens"] == 65536


def test_param_error_drops_json_mode(cfg, monkeypatch):
    calls = install(monkeypatch, [FakeResp(400, {"error": {"code": "1214", "message": "response_format 无效"}}),
                                  FakeResp(sse=OK)])
    client = LLMClient(cfg)
    client.chat_json("s", "u", cache=False)
    assert "response_format" in calls[0]["body"] and "response_format" not in calls[1]["body"]
    assert calls[1]["body"]["reasoning_effort"] == "max"          # 思考等级保留


def test_content_filter_only_skips_that_request(cfg, monkeypatch):
    install(monkeypatch, [FakeResp(400, {"error": {"code": "1301", "message": "系统检测到输入或生成内容可能包含不安全或敏感内容"}})])
    client = LLMClient(cfg)
    with pytest.raises(LLMError) as ei:
        client.chat_json("s", "u", cache=False)
    assert "安全审核" in str(ei.value) and client.dead_reason() is None


def test_chat_json_many_keeps_order_and_caches(cfg, monkeypatch, tmp_path):
    def answer(body):
        time.sleep(random.random() * 0.01)
        q = body["messages"][1]["content"]
        return FakeResp(sse=sse(["……"], [json.dumps({"id": q})], usage={"prompt_tokens": 10, "completion_tokens": 20}))

    calls = install(monkeypatch, [answer])
    store = Store(tmp_path / "t.sqlite")
    reqs = [("s", f"q{i}") for i in range(7)]
    res = LLMClient(cfg, store).chat_json_many(reqs)
    assert [r[0]["id"] for r in res] == [f"q{i}" for i in range(7)] and all(r[2] is None for r in res)
    assert len(calls) == 7
    again = LLMClient(cfg, store)
    res2 = again.chat_json_many(reqs)
    assert [r[0]["id"] for r in res2] == [f"q{i}" for i in range(7)]
    assert len(calls) == 7 and again.cache_hits == 7               # 第二次全部走缓存，不再花钱


def test_probe_estimates_reasoning_tokens(cfg, monkeypatch):
    install(monkeypatch, [FakeResp(sse=sse(["想" * 900], ['{"ok": true}'], usage={"prompt_tokens": 20, "completion_tokens": 700}))])
    row = LLMClient(cfg).probe()[0]
    assert row["ok"] and row["json"] == {"ok": True}
    assert row["reasoning_estimated"] and 600 < row["reasoning_tokens"] < 700


def test_extract_json_ignores_think_block():
    assert extract_json('<think>先想想 {"x": 1}</think>{"facts": []}') == {"facts": []}


def test_provider_override_by_name_keeps_defaults():
    m = merge_providers(DEFAULTS["llm"]["providers"], [{"name": "zhipu", "model": "glm-5.3-flashx"},
                                                       {"name": "zhipu_free", "enabled": True}])
    assert m[0]["model"] == "glm-5.3-flashx" and m[0]["extra_body"]["reasoning_effort"] == "max"
    assert m[0]["base_url"] == "https://open.bigmodel.cn/api/paas/v4"
    assert m[1]["model"] == "glm-4.7-flash" and m[1]["enabled"] is True and len(m) == 2


def test_dotenv_found_in_project_dir(tmp_path):
    found = find_dotenv(tmp_path)
    assert found == (PROJECT_ROOT / ".env" if (PROJECT_ROOT / ".env").exists() else None)
    (tmp_path / ".env").write_text("X=1\n")
    assert find_dotenv(tmp_path) == tmp_path / ".env"


def test_extractor_batches_once_per_article(tmp_path):
    class CountingLLM:
        def __init__(self):
            self.n = 0

        def chat_json_many(self, reqs, cache=True):
            self.n += len(reqs)
            return [({"facts": [], "team_events": []}, "fake", None) for _ in reqs]

    fake = CountingLLM()
    a = Article(url="https://www.marca.com/x.html", title="Previa", summary="El Betis prepara el partido.", domain="marca.com")
    ex = Extractor(fake, Store(tmp_path / "t.sqlite"), TeamRegistry(), lambda d: 0.8)
    b = Article(url="https://www.marca.com/y.html", title="Previa del derbi", summary="Betis y Sevilla se miden.",
                domain="marca.com")
    st = ex.run_matches([(["Real Betis", "Sevilla"], "m1", {"Real Betis": [a, b], "Sevilla": [b]}),
                         (["Getafe", "Real Betis"], "m2", {"Real Betis": [a]})])
    assert fake.n == 1                                           # 两篇文章一批；共享的前瞻和一周两赛都不重复
    assert st["Real Betis vs Sevilla"]["articles"] == 2 and st["Getafe vs Real Betis"]["articles"] == 0


def test_stream_request_answered_with_plain_json(cfg, monkeypatch):
    body = {"choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"content": '{"facts": [], "team_events": []}', "reasoning_content": "……"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9}}
    r = FakeResp(sse=json.dumps(body).split("\n"))
    install(monkeypatch, [r])
    obj, _ = LLMClient(cfg).chat_json("s", "u", cache=False)
    assert obj == {"facts": [], "team_events": []}


def test_many_fails_fast_after_fatal(cfg, monkeypatch):
    good = FakeResp(sse=OK)
    broke = FakeResp(429, {"error": {"code": "1113", "message": "余额不足"}})
    calls = install(monkeypatch, [good, good, broke])
    client = LLMClient(cfg)
    res = client.chat_json_many([("s", f"u{i}") for i in range(20)], cache=False)
    ok = sum(r[2] is None for r in res)
    assert ok == 2 and client.dead_reason()
    assert len(calls) <= 2 + 3                                     # 欠费后只有在途的几条还会发出去
