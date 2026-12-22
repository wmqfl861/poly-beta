"""P0-3：RFEF 公告解析（只取球员一节、页眉日期、同一球员多条相加）、按日期顺序判断停赛是否服完、全名对人。离线。"""
from pathlib import Path

import pandas as pd
import pytest

from lpoly.data.rfef import RFEF, parse_sanctions, round_date
from lpoly.model.absence import match_official, match_player
from lpoly.teams import TeamRegistry

FIX = Path(__file__).parent / "fixtures"
REG = TeamRegistry()


def _text(j):
    return (FIX / f"rfef_sp2_j{j}.txt").read_text(encoding="utf-8")


def test_rfef_players_section_only():
    items = parse_sanctions(_text(15), REG)
    names = {s["player"] for s in items}
    assert "ALBERT" not in names                                   # 第 15 轮“III-DELEGADOS”里萨瓦德尔的代表
    assert len(parse_sanctions(_text(15), REG, players_only=False)) == len(items) + 1
    assert all("AMONESTACI" not in s["player_full"].upper() and "EXPULSI" not in s["player_full"].upper() for s in items)


def test_rfef_round_date_parsed():
    assert round_date(_text(16)) == pd.Timestamp("2026-11-29")
    assert round_date(_text(17)) == pd.Timestamp("2026-12-06")
    assert all(s["round_date"] == pd.Timestamp("2026-11-22") for s in parse_sanctions(_text(15), REG))
    assert round_date("sin cabecera") is None


def test_rfef_same_player_entries_are_summed():
    g = [s for s in parse_sanctions(_text(17), REG) if s["player"] == "ENRIC GALLEGO"]
    assert len(g) == 1 and g[0]["matches"] == 2 and g[0]["team"] == "Tenerife"


class _FakeRFEF(RFEF):
    def __init__(self, items_by_round):
        super().__init__(None, REG, {})
        self.items = items_by_round

    def round_sanctions(self, div, jornada):
        return [dict(s, jornada=jornada, div=div) for s in self.items.get(jornada, [])]


def _ko(*days):
    """本赛季前面 14 场（每周一场，到 11-15 为止）+ 给定的几场。轮次范围按已踢场数推，所以要有真实的场数。"""
    early = [pd.Timestamp("2026-08-23 15:00", tz="UTC") + pd.Timedelta(days=7 * k) for k in range(13)]
    return early + [pd.Timestamp(d, tz="UTC") for d in days]


def _arnau(n=1):
    return {"player": "ARNAU", "player_full": "PUIGMAL MARTINEZ, ARNAU", "team": "Mallorca", "matches": n,
            "kind": "red", "reason": "Doble amonestación", "round_date": pd.Timestamp("2026-11-29")}


def test_suspension_served_before_rescheduled_match():
    """马洛卡 11-29 红牌 → 12-06 那场已停赛 → 12-10 的补赛（延期的第 13 轮）不再停赛。以前按“已踢场数 + 1”会判成停赛。"""
    tm = {"Mallorca": _ko("2026-11-15 15:00", "2026-11-29 15:00", "2026-12-06 15:00"),
          "Andorra": _ko("2026-11-15 15:00", "2026-11-29 15:00", "2026-12-06 15:00")}
    r = _FakeRFEF({16: [_arnau()]})
    assert r.active_suspensions("SP2", tm, lookback=6) == {}


def test_fresh_suspension_is_active():
    tm = {"Mallorca": _ko("2026-11-15 15:00", "2026-11-29 15:00")}
    out = _FakeRFEF({16: [_arnau()]}).active_suspensions("SP2", tm)
    assert out["Mallorca"][0]["remaining"] == 1 and out["Mallorca"][0]["served"] == 0


def test_match_on_monday_counts_as_card_match():
    """公告日期是周日，这队周一才踢：那场就是吃牌的那场（round_date 次日 23:59 以前）。"""
    tm = {"Mallorca": _ko("2026-11-15 15:00", "2026-11-30 20:00")}
    out = _FakeRFEF({16: [_arnau()]}).active_suspensions("SP2", tm)
    assert out["Mallorca"][0]["remaining"] == 1


def test_two_match_ban_counts_down():
    tm = {"Mallorca": _ko("2026-11-15 15:00", "2026-11-29 15:00", "2026-12-06 15:00")}
    out = _FakeRFEF({16: [_arnau(2)]}).active_suspensions("SP2", tm)
    assert out["Mallorca"][0]["served"] == 1 and out["Mallorca"][0]["remaining"] == 1
    tm["Mallorca"].append(pd.Timestamp("2026-12-13 15:00", tz="UTC"))
    assert _FakeRFEF({16: [_arnau(2)]}).active_suspensions("SP2", tm) == {}


def test_bulletin_without_round_date_is_skipped():
    s = dict(_arnau(), round_date=None)
    tm = {"Mallorca": _ko("2026-11-15 15:00", "2026-11-29 15:00")}
    assert _FakeRFEF({16: [s]}).active_suspensions("SP2", tm) == {}


def _table(names):
    return pd.DataFrame({"player": names, "player_id": [str(i) for i in range(len(names))], "pos": "M",
                         "share": 0.5, "in_xi": True, "att_imp": 0.1, "def_imp": 0.1})


@pytest.mark.parametrize("full,nick,names,want", [
    ("PUIGMAL MARTINEZ, ARNAU", "ARNAU", ["Arnau Tenas", "Arnau Puigmal"], "Arnau Puigmal"),
    ("ALCARAZ GIMENEZ, RUBEN", "R. ALCARAZ", ["Rubén Alcaraz", "Ricard Sánchez"], "Rubén Alcaraz"),
    ("Perez Martinez, Francisco", "FRAN PÉREZ", ["Fran Pérez", "Pepe Pérez"], "Fran Pérez"),
    ("MORENO LOPERA, ALEXANDRE", "ALEX MORENO", ["Álex Moreno", "Moreno Pérez"], "Álex Moreno"),
    ("LOPEZ SALGUERO, JOEL", "LOPEZ", ["Hugo López", "Joel López Salguero"], "Joel López Salguero"),
    ("PEREZ MARTINEZ, FRAN", "FRAN", ["Francisco Pérez"], "Francisco Pérez"),
])
def test_match_official(full, nick, names, want):
    assert match_official(_table(names), full, nick)["player"] == want


def test_match_official_tie_returns_none():
    assert match_official(_table(["Iker Muniain", "Ander Muniain"]), "MUNIAIN GONI, JOSU", "MUNIAIN") is None


def test_single_token_name_matching_two_players_returns_none():
    assert match_player(_table(["Arnau Tenas", "Arnau Puigmal"]), "ARNAU") is None
    assert match_player(_table(["Arnau Tenas", "Dani Rodríguez"]), "ARNAU")["player"] == "Arnau Tenas"
