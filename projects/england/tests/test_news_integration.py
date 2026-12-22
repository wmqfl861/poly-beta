"""新闻链路：采集 → 大模型抽取（假 LLM）→ 入库 → 按比赛聚合。网络与 LLM 都用假数据。"""
import copy
from datetime import datetime, timezone

import pandas as pd
import yaml

from engpoly import runner
from engpoly.config import PROJECT_ROOT, Settings
from engpoly.data import news as news_mod
from engpoly.data.news import Article
from engpoly.data.polymarket import PolyGame
from engpoly.storage import DB

TEXT = ("Leicester City boss confirmed on Friday that striker Jamie Vardy will miss Saturday's game with a "
        "hamstring problem. The manager also said he expects to rotate ahead of next week's cup semi-final.")


class FakeLLM:
    model = "fake-llm"
    calls = 0

    def chat_json(self, system, user, max_tokens=1500):
        FakeLLM.calls += 1
        if "Team: Leicester" not in user:
            return {"team": "Watford", "relevant": False, "player_updates": [], "team_events": []}
        return {"team": "Leicester", "relevant": True, "source_reliability": "official",
                "player_updates": [{"player_name": "Jamie Vardy", "status": "out", "importance": "key",
                                    "position": "FWD", "evidence": "striker Jamie Vardy will miss Saturday's game",
                                    "confidence": 0.9}],
                "team_events": [{"type": "rotation_expected", "direction": "negative", "magnitude": "medium",
                                 "evidence": "he expects to rotate ahead of next week's cup semi-final",
                                 "confidence": 0.8}]}


def test_news_pipeline(tmp_path, monkeypatch):
    raw = copy.deepcopy(yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
    raw["leagues"] = {"ELC": raw["leagues"]["ELC"]}
    ctx = runner.Context(cfg=Settings(raw=raw, root=tmp_path), db=DB(tmp_path / "n.db"))
    kickoff = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=26)
    published = datetime.now(timezone.utc).replace(microsecond=0)

    game = PolyGame(base_slug="elc-lei-wat-x", sport="elc", title="Leicester City FC vs. Watford FC",
                    home="Leicester", away="Watford", kickoff_utc=kickoff)
    monkeypatch.setattr(runner, "discover", lambda c, lg, hours: [game])
    art = Article(source="google_news:BBC", url="https://example.com/leicester-team-news", title="Leicester team news",
                  summary="Vardy out", published_utc=published, body=TEXT)
    # 英冠走按场搜新闻；同一篇文章两队都有。ESPN 名单打桩成空（不联网）
    monkeypatch.setattr(news_mod, "collect_match_news",
                        lambda home, away, resolver, cfg, kickoff=None: {home: [art], away: [art]})
    monkeypatch.setattr(news_mod, "collect_team_news", lambda *a, **k: (_ for _ in ()).throw(AssertionError("英冠不该按队搜")))
    from engpoly.data import espn
    monkeypatch.setattr(espn, "league_player_stats", lambda *a, **k: (pd.DataFrame(), {}))
    monkeypatch.setattr("engpoly.ai.llm.LLMClient.from_settings", classmethod(lambda cls, s: FakeLLM()))

    stats = runner.run_news(ctx, 72)
    assert stats["articles"] == 2 and stats["players"] == 1 and stats["events"] == 1
    # 第二次运行命中缓存，不再调用大模型
    before = FakeLLM.calls
    runner.run_news(ctx, 72)
    assert FakeLLM.calls == before

    tn = runner.team_news_from_db(ctx, "Leicester", kickoff, snapshot_utc=None)
    assert "Jamie Vardy" in tn.players and tn.players["Jamie Vardy"].prob == 0.0
    assert tn.att_log < 0 and tn.opp_att_log > 0
    players = runner.news_only_players("Leicester", tn, lineup=None)
    assert players[0].importance == "key" and players[0].play_prob == 0.0
    empty = runner.team_news_from_db(ctx, "Watford", kickoff, snapshot_utc=None)
    assert not empty.players
