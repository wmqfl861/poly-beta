from datetime import datetime, timedelta, timezone

import pytest

from ligue_poly.data.news import Article, keyword_hit, parse_feed
from ligue_poly.news_ai.extract import aggregate, fact_to_pi, source_reliability, validate_facts
from ligue_poly.news_ai.llm import LLMClient, LLMError, extract_json

RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>t</title>
<item><title>OM : Gouiri incertain pour Lens</title><link>https://www.maxifoot.fr/a1</link>
<description><![CDATA[<p>L'attaquant de l'OM est <b>incertain</b> pour le d&eacute;placement &agrave; Lens.</p>]]></description>
<pubDate>Mon, 07 Dec 2026 08:00:00 +0100</pubDate></item></channel></rss>"""

ATOM = b"""<?xml version="1.0" encoding="utf-8"?><feed xmlns="http://www.w3.org/2005/Atom"><title>x</title>
<entry><title>Lyon : retour de blessure</title><link href="https://example.com/b"/>
<summary>Le milieu fait son retour dans le groupe.</summary><updated>2026-12-06T10:00:00Z</updated></entry></feed>"""


def test_parse_rss_and_atom():
    a = parse_feed(RSS, "maxifoot")
    assert len(a) == 1 and "incertain" in a[0].summary and a[0].published.tzinfo is not None
    b = parse_feed(ATOM, "ex")
    assert b[0].url == "https://example.com/b" and b[0].published.year == 2026
    assert keyword_hit(a[0].text) and keyword_hit(b[0].text)


def test_extract_json_variants():
    assert extract_json('```json\n{"facts": []}\n```') == {"facts": []}
    assert extract_json('Voici: {"facts": [{"a": "}"}]} merci')["facts"][0]["a"] == "}"
    with pytest.raises(LLMError):
        extract_json("no json here")


def _article(text, teams=("Marseille",)):
    return Article("https://www.maxifoot.fr/a1", "OM : Gouiri incertain", text, "maxifoot.fr",
                   datetime.now(timezone.utc) - timedelta(hours=3), set(teams))


def test_validate_facts_filters():
    art = _article("Amine Gouiri est incertain pour le déplacement à Lens selon l'entraîneur.")
    raw = {"facts": [
        {"team": "OM", "player": "Gouiri", "fact_type": "injury", "status": "doubtful", "confidence": 0.8,
         "evidence": "Amine Gouiri est incertain pour le déplacement", "is_official": True},
        {"team": "Marseille", "player": "Invented Guy", "fact_type": "injury", "status": "out",
         "evidence": "Amine Gouiri est incertain"},
        {"team": "Marseille", "player": "Gouiri", "fact_type": "injury", "status": "out",
         "evidence": "a phrase that is not in the article at all"},
        {"team": "Lyon", "player": "X", "fact_type": "injury", "status": "out", "evidence": "incertain pour le"},
        {"team": "Marseille", "player": None, "fact_type": "weird", "status": "out", "evidence": "incertain"},
    ]}
    squads = {"Marseille": {10: "Amine Gouiri", 11: "Mason Greenwood"}}
    facts = validate_facts(raw, art, squads)
    assert len(facts) == 1
    f = facts[0]
    assert f.team == "Marseille" and f.player_id == 10 and f.status == "doubtful"
    assert f.reliability == 0.75


def test_aggregate_latest_reliable_and_caps():
    now = datetime.now(timezone.utc)
    art = _article("x")
    mk = lambda **kw: validate_facts({"facts": [dict({"team": "Marseille", "evidence": "x x x x x x"}, **kw)]},
                                     _article("x x x x x x"), {})[0]
    old_off = mk(player="Gouiri", fact_type="injury", status="out", is_official=True, confidence=0.9)
    old_off.published = now - timedelta(hours=30)
    new_rumor = mk(player="Gouiri", fact_type="injury", status="available", is_rumor=True, confidence=0.6)
    new_rumor.published = now - timedelta(hours=1)
    rot = mk(fact_type="rotation", rotation_level="heavy", status="unknown", is_official=True, confidence=1.0)
    conflict = [mk(fact_type="internal_conflict", direction="negative", status="unknown", confidence=1.0)
                for _ in range(10)]
    st = aggregate([old_off, new_rumor, rot] + conflict, now=now)["Marseille"]
    item = next(iter(st.availability.values()))
    assert item["status"] == "out"  # 官方旧消息（衰减后）仍高于新的传闻
    assert st.rotation_mult < 0.75
    assert st.soft_log_att >= -0.08 - 1e-12


def test_expected_return_before_match_ignored():
    now = datetime.now(timezone.utc)
    f = validate_facts({"facts": [{"team": "Marseille", "player": "Gouiri", "fact_type": "injury", "status": "out",
                                   "expected_return": (now + timedelta(days=1)).strftime("%Y-%m-%d"),
                                   "evidence": "x x x x x x", "confidence": 0.9}]}, _article("x x x x x x"), {})
    st = aggregate(f, match_date=now + timedelta(days=5), now=now)
    assert not st.get("Marseille") or not st["Marseille"].availability


def test_fact_to_pi_and_reliability():
    f = validate_facts({"facts": [{"team": "Marseille", "player": "A", "fact_type": "suspension", "status": "unknown",
                                   "evidence": "x x x x x x"}]}, _article("x x x x x x"), {})[0]
    assert fact_to_pi(f) == 0.0
    assert source_reliability("https://www.ligue1.com/fr/articles/x") == 1.0
    assert source_reliability("https://news.google.com/x", "L'Équipe") == 0.75
    assert source_reliability("https://randomblog.example/x") == 0.5


class FakeResp:
    def __init__(self, code, payload=None, text=""):
        self.status_code, self._p, self.text = code, payload, text

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.bodies = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.bodies.append(dict(json))
        return self.responses.pop(0)


def test_llm_client_drops_response_format_and_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    ok = FakeResp(200, {"choices": [{"message": {"content": '{"facts": []}'}}]})
    sess = FakeSession([FakeResp(400, text="response_format not supported"), FakeResp(429, text="slow"), ok])
    c = LLMClient("https://x/v1", "k", "m", session=sess)
    assert c.chat_json("s", "u") == {"facts": []}
    assert "response_format" in sess.bodies[0] and "response_format" not in sess.bodies[1]


BING = b"""<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel><title>OM bless\xc3\xa9 - BingActualit\xc3\xa9s</title>
<item><title>OM : Bruno Genesio annonce un nouveau bless\xc3\xa9 avant Nice</title>
<link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;aid=&amp;tid=6b&amp;url=https%3a%2f%2fwww.foot-sur7.fr%2f798906-om-bruno-genesio&amp;c=1&amp;mkt=fr-fr</link>
<description>Le coach de l'OM a confirm\xc3\xa9 un nouveau forfait.</description><pubDate>Fri, 04 Dec 2026 04:54:00 GMT</pubDate></item>
</channel></rss>"""


def test_bing_feed_links_are_unwrapped():
    a = parse_feed(BING, "bing")
    assert a[0].url == "https://www.foot-sur7.fr/798906-om-bruno-genesio"


def test_search_urls_by_engine():
    from ligue_poly.data.news import search_urls

    labels = {"Marseille": "Olympique de Marseille", "Lens": "RC Lens"}
    b = search_urls(labels, "bing")
    g = search_urls(labels, "google")
    # Bing：每队 2 条（伤停；大名单/发布会/首发预测）+ 纪律 2 条 + 首发预测 3 条；按时间排序
    assert all("bing.com/news/search" in u and "sortbydate" in u for u, _ in b) and len(b) == 9
    assert sum("convoqu" in u for u, _ in b) == 2
    assert all("news.google.com" in u for u, _ in g) and len(g) == 5
    assert any("compos" in u for u, _ in b) and any("compos" in u for u, _ in g)
    assert search_urls(labels, "none") == []
    assert ("Marseille" in {t for _, t in b})


def test_collect_uses_query_team_fallback(monkeypatch):
    from ligue_poly.data import news as news_mod

    item = (b"<rss><channel><item><title>Le coach confirme un forfait</title><link>https://x.fr/1</link>"
            b"<description>Un joueur est forfait.</description></item></channel></rss>")
    monkeypatch.setattr(news_mod, "fetch_feed", lambda url, session=None: news_mod.parse_feed(item, "x"))
    out = news_mod.collect([], {"Lens": "RC Lens"}, 48, {"Lens"}, search_engine="bing")
    assert len(out) == 1 and out[0].teams == {"Lens"}


def test_llm_body_for_thinking_model():
    ok = FakeResp(200, {"choices": [{"message": {"reasoning_content": "let me think {\"facts\": [1]}",
                                                 "content": '{"facts": []}'}}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 900}})
    sess = FakeSession([ok])
    c = LLMClient("https://open.bigmodel.cn/api/paas/v4", "k", "glm-5.3-flash", session=sess,
                  extra_body={"thinking": {"type": "enabled"}, "reasoning_effort": "max"})
    assert c.chat_json("s", "u") == {"facts": []}  # 只解析 content，不解析思考过程
    body = sess.bodies[0]
    assert body["reasoning_effort"] == "max" and body["thinking"] == {"type": "enabled"}
    assert "temperature" not in body and "max_tokens" not in body
    assert c.tokens_in == 120 and c.tokens_out == 900
