"""read_news 的离线试验台：假 LLM（记录每批读了哪些文章，可注入失败 / 延时）、假新闻。不联网、不调智谱。
审核试验台 repro/_news_harness.py 的测试版。"""
from __future__ import annotations

import re
import time
from types import SimpleNamespace

import pandas as pd

from blpoly.config import load_config
from blpoly.news.sources import Article
from blpoly.pipeline import MatchInput

NAMES = ["Kane", "Musiala", "Olise", "Kimmich", "Neuer", "Laimer", "Upamecano", "Davies", "Goretzka", "Gnabry", "Pavlovic", "Stanisic",
         "Urbig", "Tah", "Karl", "Bischof", "Guerreiro", "Boey"]


class FakeLLM:
    """calls：每次调用读到的 article_id 列表（类属性，所有实例共用）。reply(ids, user) 生成回复；fail=True 抛异常；
    sleep 秒数模拟耗时；timeouts 记下每次传进来的 timeout。"""

    calls: list[list[str]] = []
    timeouts: list = []
    opponents: list = []

    def __init__(self, reply=None, fail=False, sleep=0.0):
        self.reply, self.fail, self.sleep = reply, fail, sleep

    def chat_json(self, system, user, temperature=None, timeout=None):
        ids = re.findall(r"\[article_id=(\w+)\]", user)
        FakeLLM.calls.append(ids)
        FakeLLM.timeouts.append(timeout)
        m = re.search(r"对手: (.+)", user)
        FakeLLM.opponents.append(m.group(1).strip() if m else None)
        if self.sleep:
            time.sleep(self.sleep)
        if self.fail:
            raise RuntimeError("模拟：LLM 超时")
        if callable(self.reply):
            return self.reply(ids, user)
        return self.reply if self.reply is not None else {"events": []}


def injury_reply(ids, user):
    """每批前两篇各给一条「缺阵」事件（证据句和假新闻正文一致）。"""
    out = []
    for i in ids[:2]:
        m = re.search(rf"\[article_id={i}\][^\n]*\n标题: FC Bayern München: (\w+) fällt aus", user)
        who = m.group(1) if m else "Kane"
        out.append({"article_id": i, "player": who, "player_team": "self", "event_type": "injury", "status": "out",
                    "certainty": 0.9, "evidence": f"muss auf {who} verzichten"})
    return {"events": out}


def make_cfg(tmp, per_call=6, workers=1, budget=None, batch_min=None):
    cfg = load_config(None)
    cfg.data_dir = str(tmp / "data")
    llm = dict(provider="zhipu", model="fake-model", articles_per_call=per_call, workers=workers, timeout=600)
    if budget is not None:
        llm["budget_sec"] = budget
    if batch_min is not None:
        llm["batch_min_sec"] = batch_min
    cfg.llm = SimpleNamespace(**llm)
    cfg.adjustments.news.google_news = False
    cfg.adjustments.news.team_feeds = False
    return cfg


def make_job(mod, kickoff, home="Bayern Munich", away="Hoffenheim", raw=("FC Bayern München", "TSG Hoffenheim")):
    inp = MatchInput("BL1", home, away, kickoff, squads={})
    return mod.Job("BL1", None, inp, raw, None)


def bayern_articles(n, now, start=0):
    """n 篇都提到拜仁、都含伤停关键词的假新闻（标题各不相同）；编号越大越新。"""
    out = []
    for i in range(start, start + n):
        who = NAMES[i % len(NAMES)]
        out.append(Article("kicker_team", f"https://example.test/bayern/{i}", f"FC Bayern München: {who} fällt aus",
                           f"Der FC Bayern München muss auf {who} verzichten, er fällt verletzt aus.",
                           now - pd.Timedelta(hours=60) + pd.Timedelta(minutes=30 * i)))
    return out


def run(mod, monkeypatch, jobs, pool, cfg, now, llm_factory, budget_sec=None):
    """调用 scripts/run_matchday.py 的 read_news，把 from_config 换成假客户端。返回 (统计, 本次 LLM 调用列表)。"""
    import blpoly.news.llm_client as lc

    FakeLLM.calls, FakeLLM.timeouts, FakeLLM.opponents = [], [], []
    monkeypatch.setattr(lc, "from_config", lambda _cfg: llm_factory())
    st = mod.read_news(jobs, pool, cfg, now, budget_sec=budget_sec)
    return st, list(FakeLLM.calls)
