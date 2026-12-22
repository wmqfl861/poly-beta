"""LigaInsider 页面解析（用最小化的仿制 HTML，结构和真实页面一致）。"""
from blpoly.data.ligainsider import days_out, parse_player_page, parse_team_page, start_rates, to_absences

TEAM_HTML = """
<div class="player_position_row"><div class="player_position_column mx-auto d-block ">
  <div class="sub_child" style="display: block;"><div class="bottom_icon"><img alt="Angeschlagen" title="Angeschlagen"></div>
    <div class="player_name"><a href="/jonas-urbig_26101/">Urbig</a></div></div>
  <div class="sub_child" style="display: none;"><div class="player_name"><a href="/sven-ulreich_205/">Ulreich</a></div></div>
</div></div>
<div class="player_position_row"><div class="player_position_column">
  <div class="player_name"><a href="/jonathan-tah_1/">Tah</a></div></div></div>
Letzte Aktualisierung: Gestern | 07.12.2026 14:27
<h3 class="text-uppercase text-start">Gegen TSG Hoffenheim fehlen</h3>
<div class="small_table_holder">
 <div class="small_table_row"><div class="small_table_column1"><div class="left_icon"><img alt="Rote Karte" title="Rote Karte"></div>
   <div class="left_title"><strong><a href="/joshua-kimmich_5768/">Joshua Kimmich</a></strong></div></div>
   <div class="small_table_column2"><span>Sperre</span></div><div class="small_table_column3"><span></span></div>
   <div class="small_table_column4"><span></span></div></div>
 <div class="small_table_row"><div class="small_table_column1"><div class="left_icon"><img alt="Verletzung" title="Verletzung"></div>
   <div class="left_title"><strong><a href="/harry-kane_4828/">Harry Kane</a></strong></div></div>
   <div class="small_table_column2"><span></span></div><div class="small_table_column3"><span><a href="#">"Kane fällt aus"</a></span></div>
   <div class="small_table_column4"><span>2 Wochen und 4 Tagen</span></div></div>
</div>
"""


def test_parse_team_page_missing_and_predicted():
    info = parse_team_page(TEAM_HTML, "Bayern Munich")
    assert info.opponent == "TSG Hoffenheim"
    assert [m["player"] for m in info.missing] == ["Joshua Kimmich", "Harry Kane"]
    assert info.missing[0]["kind"] == "suspension" and info.missing[1]["days_out"] == 18
    assert [(p["short"], p["doubtful"]) for p in info.predicted] == [("Urbig", True), ("Tah", False)]
    ab = {a.player: a for a in to_absences(info)}
    assert ab["Joshua Kimmich"].prob_out == 1.0
    assert 0.6 < ab["Harry Kane"].prob_out < 0.75  # 没有首发占比时按缺阵 18 天打折
    info.missing[1]["start_rate"], info.missing[1]["position"] = 0.62, "FWD"
    ab = {a.player: a for a in to_absences(info)}
    assert ab["Harry Kane"].prob_out == 0.95 and ab["Harry Kane"].position == "FWD"
    assert start_rates(info)["Harry Kane"] == (0.62, "FWD")


def test_player_page_and_durations():
    html = ('<div class="player_progress_info"> <span>ST</span> <span>2.</span></div>'
            '<h4 class="float-start">Startelf:</h4> <span class="float-end">62% <small>(719 / 1.151 Minuten)</small></span>')
    assert parse_player_page(html) == {"start_rate": 0.62, "position": "FWD"}
    assert days_out("1 Monat und 1 Tag") == 31 and days_out("3 Tagen") == 3 and days_out("") is None


def test_missing_absence_box_is_reported(tmp_path, monkeypatch):
    """12-14 实测：球队页取得到，但没有「Gegen … fehlen」那一节，以前报告里看不出来（缺阵 0 人、不告警）。"""
    import pandas as pd

    import blpoly.data.ligainsider as li
    import e2e_helpers as E
    from blpoly.runstatus import STATUS

    no_box = parse_team_page(TEAM_HTML.split("Letzte Aktualisierung")[0], "Werder Bremen")
    assert no_box.opponent is None and no_box.missing == [] and len(no_box.predicted) == 2
    full = parse_team_page(TEAM_HTML, "Bayern Munich")
    monkeypatch.setattr(li, "fetch_teams", lambda teams, **k: {"Bayern Munich": full, "Werder Bremen": no_box})
    mod = E.load_script()
    STATUS.reset()
    absences, squads = {}, {}
    got = mod.add_ligainsider(["Bayern Munich", "Werder Bremen"], absences, squads, tmp_path, pd.Timestamp("2026-12-14T10:00Z"))
    lines = "\n".join(STATUS.lines())
    assert got == {"Bayern Munich", "Werder Bremen"} and len(absences["Bayern Munich"]) == 3
    assert "1 / 2 支球队的页面上没有「Gegen … fehlen」缺阵一节" in lines and "Werder Bremen" in lines
    STATUS.reset()
