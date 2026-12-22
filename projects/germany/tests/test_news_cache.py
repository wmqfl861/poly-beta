"""F6：按文章缓存读新闻（blpoly/news/cache.py + read_news）。全部用假 LLM，不联网、不调智谱。"""
import json
import re

import pandas as pd
import pytest

import e2e_helpers as E
import news_helpers as N
from blpoly.features.availability import Player
from blpoly.news import cache as ncache
from blpoly.news.extractor import EXTRACT_VERSION
from blpoly.news.sources import Article

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=26)


@pytest.fixture(scope="module")
def mod():
    return E.load_script()


def only_kane_musiala(ids, user):
    """按内容给事件：只有写 Kane / Musiala 缺阵的文章读出一条事件，别的文章没有事件。"""
    out = []
    for i in ids:
        m = re.search(rf"\[article_id={i}\][^\n]*\n标题: FC Bayern München: (\w+) fällt aus", user)
        if m and m.group(1) in ("Kane", "Musiala"):
            out.append({"article_id": i, "player": m.group(1), "player_team": "self", "event_type": "injury", "status": "out",
                        "certainty": 0.9, "evidence": f"muss auf {m.group(1)} verzichten"})
    return {"events": out}


def _files(tmp_path):
    return sorted((tmp_path / "data/cache/news_v3").glob("*.json"))


def test_new_article_reads_only_the_new_one(tmp_path, mod, monkeypatch):
    """审核复现 F6：12 篇之后多 1 篇新稿，以前 LLM 调用 2 次、读 12 篇（11 篇是读过的）。"""
    cfg = N.make_cfg(tmp_path)
    first = N.bayern_articles(12, NOW)
    st, calls = N.run(mod, monkeypatch, [N.make_job(mod, KO)], first, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    assert len(calls) == 2 and st["read"] == 12 and len(_files(tmp_path)) == 12
    st, calls = N.run(mod, monkeypatch, [N.make_job(mod, KO)], first, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    assert calls == [] and st["cached"] == 12                                # 原样再扫：全中缓存
    second = first + N.bayern_articles(1, NOW, start=12)                     # 多 1 篇更新的；最旧的一篇被挤出 12 篇的上限
    j = N.make_job(mod, KO)
    st, calls = N.run(mod, monkeypatch, [j], second, cfg, NOW + pd.Timedelta(hours=6), lambda: N.FakeLLM(only_kane_musiala))
    new_id = N.bayern_articles(1, NOW, start=12)[0].id
    assert calls == [[new_id]] and st["read"] == 1 and st["cached"] == 11
    assert j.inp.news["Bayern Munich"]["cached"] == 11 and j.inp.news["Bayern Munich"]["read"] == 1
    assert [a.player for a in j.inp.news["Bayern Munich"]["absences"]] == ["Musiala"]   # 写 Kane 的那篇最旧，被挤出上限


def test_articles_without_events_are_not_reread(tmp_path, mod, monkeypatch):
    cfg = N.make_cfg(tmp_path)
    arts = N.bayern_articles(6, NOW)
    N.run(mod, monkeypatch, [N.make_job(mod, KO)], arts, cfg, NOW, lambda: N.FakeLLM({"events": []}))
    payloads = [json.loads(f.read_text(encoding="utf-8")) for f in _files(tmp_path)]
    assert len(payloads) == 6 and all(p["raw_events"] == [] for p in payloads)
    st, calls = N.run(mod, monkeypatch, [N.make_job(mod, KO)], arts, cfg, NOW, lambda: N.FakeLLM({"events": []}))
    assert calls == [] and st["cached"] == 6


def test_failed_batch_is_retried_next_time(tmp_path, mod, monkeypatch):
    cfg = N.make_cfg(tmp_path, per_call=6)
    arts = N.bayern_articles(12, NOW)
    n = {"i": 0}

    class HalfFail(N.FakeLLM):
        def chat_json(self, system, user, temperature=None, timeout=None):
            n["i"] += 1
            if n["i"] == 1:
                N.FakeLLM.calls.append(re.findall(r"\[article_id=(\w+)\]", user))
                raise RuntimeError("模拟：第一批超时")
            return super().chat_json(system, user, temperature, timeout)

    j = N.make_job(mod, KO)
    st, calls = N.run(mod, monkeypatch, [j], arts, cfg, NOW, lambda: HalfFail(only_kane_musiala))
    assert len(calls) == 2 and st["failed"] == 6 and st["read"] == 6 and len(_files(tmp_path)) == 6
    assert j.inp.news["Bayern Munich"]["unread"] == 6
    failed_ids = set(calls[0])
    st, calls = N.run(mod, monkeypatch, [N.make_job(mod, KO)], arts, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    assert len(calls) == 1 and set(calls[0]) == failed_ids and st["cached"] == 6 and st["read"] == 6


def test_changed_summary_is_reread(tmp_path, mod, monkeypatch):
    cfg = N.make_cfg(tmp_path)
    arts = N.bayern_articles(3, NOW)
    N.run(mod, monkeypatch, [N.make_job(mod, KO)], arts, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    a = arts[1]
    changed = [arts[0], Article(a.source, a.url, a.title, a.summary + " Update: er trainiert wieder.", a.published), arts[2]]
    assert changed[1].id == a.id                                            # 同一个链接（id 不变），只是摘要改了
    st, calls = N.run(mod, monkeypatch, [N.make_job(mod, KO)], changed, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    assert calls == [[a.id]] and st["cached"] == 2


def test_cached_raw_events_are_revalidated_with_current_squad(tmp_path, mod, monkeypatch):
    """缓存里存的是校验之前的原始事件：名单变了（上次没取到 / 球员转会）不用作废缓存，按新名单重新校验。"""
    cfg = N.make_cfg(tmp_path)
    arts = N.bayern_articles(2, NOW)                                        # Kane、Musiala 各一篇
    j1 = N.make_job(mod, KO)
    N.run(mod, monkeypatch, [j1], arts, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    assert sorted(a.player for a in j1.inp.news["Bayern Munich"]["absences"]) == ["Kane", "Musiala"]   # 没有名单：原写法
    j2 = N.make_job(mod, KO)
    j2.inp.squads["Bayern Munich"] = [Player("Harry Kane", "Bayern Munich", "FWD"), Player("Joshua Kimmich", "Bayern Munich", "MID")]
    st, calls = N.run(mod, monkeypatch, [j2], arts, cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))
    assert calls == [] and st["cached"] == 2
    assert [a.player for a in j2.inp.news["Bayern Munich"]["absences"]] == ["Harry Kane"]   # Musiala 不在新名单里：拒收


def test_events_with_foreign_article_id_are_dropped(tmp_path, mod, monkeypatch, caplog):
    cfg = N.make_cfg(tmp_path)
    arts = N.bayern_articles(2, NOW)

    def reply(ids, user):
        good = only_kane_musiala(ids, user)["events"]
        return {"events": good + [{"article_id": "a00000000", "player": "Kimmich", "event_type": "injury", "status": "out",
                                   "certainty": 0.9, "evidence": "Kimmich fällt aus"}]}

    j = N.make_job(mod, KO)
    with caplog.at_level("INFO", logger="matchday"):
        N.run(mod, monkeypatch, [j], arts, cfg, NOW, lambda: N.FakeLLM(reply))
    assert sorted(a.player for a in j.inp.news["Bayern Munich"]["absences"]) == ["Kane", "Musiala"]
    payloads = [json.loads(f.read_text(encoding="utf-8")) for f in _files(tmp_path)]
    assert all(e["article_id"] != "a00000000" for p in payloads for e in p["raw_events"])
    assert any("相关 2 篇（缓存 0 篇、新读 2 篇、没读成 0 篇）→ 2 条事件通过校验，1 条被拒" in r.getMessage() for r in caplog.records)


def test_cache_payload_and_key():
    art = Article("google_news", "https://example.test/x", "Bayern: Kane fällt aus", "Kane verletzt", NOW, publisher="kicker.de")
    k1 = ncache.article_key("glm", EXTRACT_VERSION, "Bayern Munich", "Hoffenheim", KO, art)
    assert k1 != ncache.article_key("glm", EXTRACT_VERSION, "Hoffenheim", "Bayern Munich", KO, art)          # 给另一队读：另一个键
    assert k1 != ncache.article_key("glm", EXTRACT_VERSION - 1, "Bayern Munich", "Hoffenheim", KO, art)      # 提示词版本变了：重读
    p = ncache.payload("glm", EXTRACT_VERSION, "Bayern Munich", "Hoffenheim", KO, art, [{"article_id": art.id}], 12.3, 4)
    assert p["v"] == 3 and p["article"]["publisher"] == "kicker.de" and p["article"]["title"] == art.title
    assert p["raw_events"] == [{"article_id": art.id}] and p["sec"] == 12.3 and p["batch_n"] == 4


@pytest.mark.parametrize("text", ["", "null", "[]", '{"raw_events": {"a": 1}}', '{"ok": [], "rejected": 0}', "{bad json"])
def test_cache_get_tolerates_garbage(tmp_path, text):
    (tmp_path / "k.json").write_text(text, encoding="utf-8")
    assert ncache.get(tmp_path, "k") is None
    assert ncache.get(tmp_path, "missing") is None
    (tmp_path / "ok.json").write_text('{"raw_events": [{"article_id": "a1"}, 3, "x"]}', encoding="utf-8")
    assert ncache.get(tmp_path, "ok") == [{"article_id": "a1"}]


def test_llm_unavailable_still_uses_cache(tmp_path, mod, monkeypatch):
    import blpoly.news.llm_client as lc

    cfg = N.make_cfg(tmp_path)
    arts = N.bayern_articles(6, NOW)
    N.run(mod, monkeypatch, [N.make_job(mod, KO)], arts[:4], cfg, NOW, lambda: N.FakeLLM(only_kane_musiala))

    def boom(_cfg):
        raise ValueError("缺少 API key")

    monkeypatch.setattr(lc, "from_config", boom)
    j = N.make_job(mod, KO)
    st = mod.read_news([j], arts, cfg, NOW)
    news = j.inp.news["Bayern Munich"]
    assert st["llm_unavailable"] and news["cached"] == 4 and news["unread"] == 2
    assert sorted(a.player for a in news["absences"]) == ["Kane", "Musiala"]
