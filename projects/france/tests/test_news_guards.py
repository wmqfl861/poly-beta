"""审计 P1-4（大名单的负向推断守卫）与 P1-9（事实有效期、同一球员的冲突按时间）。"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from ligue_poly.config import load_config
from ligue_poly.model.lineup import compute_player_values
from ligue_poly.news_ai.extract import Fact, aggregate
from ligue_poly.pipeline import Engine, MatchInfo, facts_from_payloads
from ligue_poly.store import Store
from ligue_poly.synthetic import synthetic_league, synthetic_squad


def _fact(team, published, **kw):
    d = dict(team=team, player=None, player_id=None, fact_type="injury", status="unknown", rotation_level="none",
             direction="neutral", expected_return=None, affects_next_match=True, is_official=False, is_rumor=False,
             confidence=0.9, evidence="e", summary_zh="x", url="u", source="s", published=published, reliability=1.0)
    d.update(kw)
    return Fact(**d)


def _engine(tmp_path):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F2"]
    hist, truth = synthetic_league("F2", seed=5)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=3))
    return e, truth


def _setup(tmp_path, n_listed=20, unmatched=0, competition=None, published_h=10, rest_days=None, rest_src=None):
    """主队 22 人的球员表；大名单 = 除头号主力外的 n_listed 人，其中 unmatched 个名字拼写对不上球员表。"""
    e, truth = _engine(tmp_path)
    h, a = truth["teams"][0], truth["teams"][1]
    kick = datetime.now(timezone.utc) + timedelta(hours=20)
    sq = compute_player_values(synthetic_squad(h, matches_played=20))
    star = sq.sort_values("presence", ascending=False).iloc[0]
    others = sq[sq["player_id"] != star["player_id"]]
    listed = others.head(n_listed)
    names = [str(n) for n in listed["name"]]
    for k in range(unmatched):  # 名单上有这个人，但名字写法对不上（例如只写了昵称）
        names[k] = f"Zzqx{k} Inconnu"
    ids = [int(p) for p, n in zip(listed["player_id"], names) if not n.startswith("Zzqx")]
    f = _fact(h, kick - timedelta(hours=published_h), fact_type="squad_list", is_official=True, confidence=0.95,
              lineup_ids=ids, lineup_names=names, competition=competition)
    info = MatchInfo("F2", h, a, kick, home_squad=sq)
    info.facts = [f]
    if rest_days is not None:
        info.rest_days[h] = rest_days
    if rest_src:
        info.extra["rest_days_src"] = {h: rest_src}
    return e, info, star, listed, names


def _missing(pred):
    return {m["player"]: m for m in pred.details["lineup"]["home"]["missing"]}


def test_squad_list_partial_match_is_positive_only(tmp_path):
    # 20 个名字只对上 18 个（90%）：不在名单的人不再一律按缺阵，只把名单里的人恢复为可出场
    e, info, star, listed, names = _setup(tmp_path, unmatched=2, rest_days=4.0)
    p = e.predict(info)
    assert star["name"] not in _missing(p) or _missing(p)[star["name"]]["pi"] > 0.0
    sl = p.details["squad_list"]["home"]
    assert sl["applied"] == "positive_only" and sl["match_rate"] == 0.9 and "匹配率" in sl["why"]
    # 全部对上：照旧负向推断（头号主力不在名单 → 缺阵）
    e2, info2, star2, _, _ = _setup(tmp_path / "b", unmatched=0, rest_days=4.0)
    p2 = e2.predict(info2)
    assert _missing(p2)[star2["name"]]["pi"] == 0.0 and p2.details["squad_list"]["home"]["applied"] == "negative"
    # 只认出 17 人：也只做正向
    e3, info3, star3, _, _ = _setup(tmp_path / "c", n_listed=17, unmatched=0, rest_days=4.0)
    assert e3.predict(info3).details["squad_list"]["home"]["applied"] == "positive_only"


def test_squad_list_match_rate_protects_previous_starter(tmp_path):
    # 匹配率 95%（21 个名字 20 个对上）：照常负向推断，但上一场首发过、却不在名单里的人按 0.5 而不是 0
    e, info, star, listed, names = _setup(tmp_path, n_listed=20, unmatched=0, rest_days=4.0)
    info.facts[0].lineup_names = names + ["Zzqx Inconnu"]  # 21 个名字、20 个对上 → 95.2%
    info.extra["prev_xi"] = {info.home: [int(star["player_id"])]}
    p = e.predict(info)
    assert p.details["squad_list"]["home"]["applied"] == "negative"
    m = _missing(p)[star["name"]]
    assert m["pi"] == 0.5 and "上一场首发" in m["reason"]


def test_squad_list_before_previous_match_is_dropped(tmp_path):
    # 名单发布于 50 小时前，而本队 2 天前（48 小时）刚踢过（例如周四欧战）：那是上一场的名单，整份不用
    e, info, star, _, _ = _setup(tmp_path, published_h=50, rest_days=2.0)
    p = e.predict(info)
    assert p.details["squad_list"]["home"]["applied"] == "dropped"
    assert star["name"] not in _missing(p) or _missing(p)[star["name"]]["pi"] > 0.0
    # 同一份名单、上一场在 3 天前：名单在那之后发布，正常使用
    e2, info2, star2, _, _ = _setup(tmp_path / "b", published_h=50, rest_days=3.0)
    assert e2.predict(info2).details["squad_list"]["home"]["applied"] == "negative"
    # 首发预测共用同一判断（以前只有它有）
    assert Engine._before_previous_match(info, info.home, info.kickoff - timedelta(hours=50))
    assert not Engine._before_previous_match(info2, info2.home, info2.kickoff - timedelta(hours=50))


def test_unknown_competition_list_needs_rest_days(tmp_path):
    # 没有休息天数（无法排除周中欧战）且大模型标为 unknown：只做正向
    e, info, star, _, _ = _setup(tmp_path, competition="unknown")
    sl = e.predict(info).details["squad_list"]["home"]
    assert sl["applied"] == "positive_only" and "欧战" in sl["why"]
    # 休息天数只来自联赛历史（看不到欧战/杯赛）：同样要求标注为联赛
    e2, info2, _, _, _ = _setup(tmp_path / "b", competition="unknown", rest_days=6.0, rest_src="league")
    assert e2.predict(info2).details["squad_list"]["home"]["applied"] == "positive_only"
    # 标为 league：可以负向推断
    e3, info3, star3, _, _ = _setup(tmp_path / "c", competition="league")
    p3 = e3.predict(info3)
    assert p3.details["squad_list"]["home"]["applied"] == "negative" and _missing(p3)[star3["name"]]["pi"] == 0.0
    # 有全部赛事的休息天数（ESPN）：unknown 也可以
    e4, info4, _, _, _ = _setup(tmp_path / "d", competition="unknown", rest_days=6.0)
    assert e4.predict(info4).details["squad_list"]["home"]["applied"] == "negative"


def test_competition_round_trips_through_payload():
    f = _fact("Lyon", datetime.now(timezone.utc), fact_type="squad_list", competition="league")
    g = facts_from_payloads([f.as_dict()])[0]
    assert g.competition == "league"
    d = f.as_dict()
    d.pop("competition")  # 旧记录没有这个字段
    assert facts_from_payloads([d])[0].competition is None


def test_long_absence_survives_lookback(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=8)  # 超过 120 小时的常规窗口
    long_out = _fact("Paris SG", old, player="Kvaratskhelia", status="out", absence_matches=4, summary_zh="伤停一个月")
    short = _fact("Paris SG", old, player="Doue", status="doubtful", summary_zh="出战成疑")
    ancient = _fact("Paris SG", now - timedelta(days=70), player="Ruiz", status="out", absence_matches=30)
    fresh = _fact("Paris SG", now - timedelta(hours=5), player="Hakimi", status="doubtful")
    st.save_facts("a1", [long_out, short, ancient, fresh])
    got = {d["player"] for d in st.recent_facts(hours=120)}
    assert got == {"Kvaratskhelia", "Hakimi"}  # 长伤停仍加载；普通旧消息与 60 天以前的不加载
    assert {d["player"] for d in st.recent_facts(hours=120, long_hours=None)} == {"Hakimi"}  # 旧行为
    facts = facts_from_payloads(st.recent_facts(hours=120))
    state = aggregate(facts, match_date=now + timedelta(days=1), now=now)["Paris SG"]
    assert any(v["player"] == "Kvaratskhelia" and v["pi"] == 0.0 for v in state.availability.values())
    # 缺阵期（约每周一场 + 2 天）过了就不再适用
    state2 = aggregate(facts, match_date=now + timedelta(days=30), now=now)["Paris SG"]
    assert not any(v["player"] == "Kvaratskhelia" for v in state2.availability.values())


def test_later_return_overrides_earlier_out():
    now = datetime.now(timezone.utc)
    md = now + timedelta(hours=20)
    # 官方 24 小时前"缺阵"（权重 1.0，衰减后 ≈0.63）vs 媒体 2 小时前"已回到大名单"（权重 0.6，≈0.58）
    out = _fact("Lyon", now - timedelta(hours=24), player="Tolisso", player_id=7, status="out", is_official=True)
    back = _fact("Lyon", now - timedelta(hours=2), player="Tolisso", player_id=7, status="available", confidence=0.8,
                 reliability=0.75)
    item = aggregate([out, back], match_date=md, now=now)["Lyon"].availability[7]
    assert item["status"] == "available" and item["pi"] == 1.0
    # 顺序无关
    assert aggregate([back, out], match_date=md, now=now)["Lyon"].availability[7]["status"] == "available"
    # 更晚的那条可信度不到一半（传闻）：仍以官方缺阵为准
    rumor = _fact("Lyon", now - timedelta(hours=2), player="Tolisso", player_id=7, status="available", confidence=0.6,
                  reliability=0.75, is_rumor=True)
    assert aggregate([out, rumor], match_date=md, now=now)["Lyon"].availability[7]["status"] == "out"
    # 停赛期内的 LFP 停赛（规则）：只有更晚的官方消息才能推翻
    susp = _fact("Lyon", now - timedelta(days=3), player="Tolisso", player_id=7, fact_type="suspension", status="out",
                 is_official=True, effective_from=(now - timedelta(days=1)).strftime("%Y-%m-%d"), suspension_matches=1)
    st = aggregate([susp, back], match_date=md, now=now)["Lyon"].availability[7]
    assert st["status"] == "out" and st["pi"] == 0.0
    club = _fact("Lyon", now - timedelta(hours=1), player="Tolisso", player_id=7, status="available", is_official=True)
    assert aggregate([susp, club], match_date=md, now=now)["Lyon"].availability[7]["status"] == "available"
    # 存疑（doubtful）不算"相反"：取可信度 × 新近度最高的
    doubt = _fact("Lyon", now - timedelta(hours=1), player="Tolisso", player_id=7, status="doubtful", confidence=0.5)
    assert aggregate([out, doubt], match_date=md, now=now)["Lyon"].availability[7]["status"] == "out"
