"""试验性清单纸面记录：窗口筛选、去重、更新收盘报价、按比分结算。"""
import pandas as pd
import pytest

from blpoly import paper
from blpoly.model.markets import MarketSpec


def _cands(now, hrs, ask=0.30, bid=0.28, ev=0.12):
    ko = now + pd.Timedelta(hours=hrs)
    rows = [
        # 主队进球小 1.5（team_over 1.5 的 No）——符合规则
        {"league": "BL1", "home": "Dortmund", "away": "Augsburg", "home_label": "Borussia Dortmund", "away_label": "FC Augsburg",
         "kickoff_utc": ko, "market": "Borussia Dortmund 进球 小 1.5", "pm_type": "soccer_team_totals", "outcome": "Under",
         "token_id": "111", "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": 0.40, "q_ref": 0.30, "gap_big": True,
         "best_bid": bid, "best_ask": ask, "cost": ask + 0.01, "ev": ev},
        # 模型概率 25%，在 35%–65% 区间外：照样记下来，但只作对照
        {"league": "BL1", "home": "Dortmund", "away": "Augsburg", "home_label": "Borussia Dortmund", "away_label": "FC Augsburg",
         "kickoff_utc": ko, "market": "FC Augsburg 进球 大 1.5", "pm_type": "soccer_team_totals", "outcome": "Over",
         "token_id": "444", "spec": MarketSpec("team_over", 1.5, "away"), "q_model": 0.25, "q_ref": 0.22, "gap_big": False,
         "best_bid": 0.18, "best_ask": 0.20, "cost": 0.21, "ev": 0.19},
        # 胜平负不在试验性清单里
        {"league": "BL1", "home": "Dortmund", "away": "Augsburg", "home_label": "Borussia Dortmund", "away_label": "FC Augsburg",
         "kickoff_utc": ko, "market": "Borussia Dortmund 胜", "pm_type": "moneyline", "outcome": "Yes",
         "token_id": "222", "spec": MarketSpec("home_win"), "q_model": 0.60, "q_ref": 0.65, "gap_big": False,
         "best_bid": 0.5, "best_ask": 0.52, "cost": 0.53, "ev": 0.13},
        # EV 不够
        {"league": "BL1", "home": "Dortmund", "away": "Augsburg", "home_label": "Borussia Dortmund", "away_label": "FC Augsburg",
         "kickoff_utc": ko, "market": "双方都进球", "pm_type": "both_teams_to_score", "outcome": "Yes",
         "token_id": "333", "spec": MarketSpec("btts_yes"), "q_model": 0.62, "q_ref": 0.63, "gap_big": False,
         "best_bid": 0.6, "best_ask": 0.62, "cost": 0.63, "ev": -0.02},
    ]
    return pd.DataFrame(rows)


def test_record_window_dedupe_and_settle(tmp_path):
    path = tmp_path / "paper/experimental.csv"
    now = pd.Timestamp("2026-12-11T12:00:00Z")
    band = (0.35, 0.65)
    assert paper.record(_cands(now, 48), now, path, q_band=band) == 0  # 离开球太远，不记
    now2 = now + pd.Timedelta(hours=24)
    assert paper.record(_cands(now, 48), now2, path, q_band=band) == 2  # 开球前 24 小时：两类盘口里 EV ≥ 8% 的 2 注
    assert paper.record(_cands(now, 48), now2 + pd.Timedelta(hours=1), path, q_band=band) == 0  # 同一结果不重复记
    # 开球前 1 小时的扫描只更新报价，用作收盘价
    late = now + pd.Timedelta(hours=47)
    assert paper.record(_cands(now, 48, ask=0.36, bid=0.34), late, path, q_band=band) == 0
    d = paper.load(path)
    assert len(d) == 2 and list(d["in_band"].astype(str)) == ["True", "False"]
    assert d.loc[0, "kind"] == "team_over" and str(d.loc[0, "negate"]) == "True"
    assert abs(float(d.loc[0, "last_ask"]) - 0.36) < 1e-9 and float(d.loc[0, "last_hrs"]) < 2

    ko = now + pd.Timedelta(hours=48)
    res = pd.DataFrame({"league": ["BL1"], "kickoff": [ko], "home": ["Borussia Dortmund"], "away": ["FC Augsburg"],
                        "finished": [True], "hg": [1], "ag": [1]})
    assert paper.settle(path, res, now=ko - pd.Timedelta(hours=1)) == 0  # 还没开球不结算
    assert paper.settle(path, res, now=ko + pd.Timedelta(hours=3)) == 2
    d = paper.load(path)
    assert float(d.loc[1, "win"]) == 0.0  # 奥格斯堡只进 1 球：「大 1.5」输
    # 多特只进 1 球：「小 1.5」赢；成本 0.31 → 每单位赚 1/0.31 - 1
    assert d.loc[0, "status"] == "settled" and float(d.loc[0, "win"]) == 1.0
    assert abs(float(d.loc[0, "pnl"]) - (1 / 0.31 - 1)) < 1e-3
    assert abs(float(d.loc[0, "clv"]) - (0.35 / 0.31 - 1)) < 1e-3
    text = "\n".join(paper.summary_lines(path))
    assert "正式规则（模型概率在区间内）" in text and "区间外（只作对照）" in text and "⚠" in text


def test_news_moves_record_and_summary(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from blpoly.model.markets import MarketSpec
    path = tmp_path / "paper/news_moves.csv"
    ko = pd.Timestamp("2026-12-12T14:30:00Z")
    adj = pd.DataFrame({"side": ["home"], "source": ["availability"], "reason": ["Dortmund 进攻端缺阵"], "pct": [-0.08]})
    p = SimpleNamespace(inp=SimpleNamespace(home="Dortmund", away="Augsburg"), lam_model=(2.0, 1.0), rho=-0.05, adjustments=adj)

    def cands(q, bid, ask):
        return pd.DataFrame([{"league": "BL1", "home": "Dortmund", "away": "Augsburg", "kickoff_utc": ko, "market": "Dortmund 胜",
                              "pm_type": "moneyline", "token_id": "t1", "spec": MarketSpec("home_win"), "q_model": q,
                              "best_bid": bid, "best_ask": ask}])
    # 第一次扫描：伤停让主胜概率从约 59% 降到 52%（delta 约 −7 个点），市场中间价 0.60
    assert paper.record_news_moves([p], cands(0.52, 0.59, 0.61), ko - pd.Timedelta(hours=24), path) == 1
    # 开球前 1 小时：市场跟着跌到 0.55 —— 往我们修正的方向走了
    assert paper.record_news_moves([p], cands(0.52, 0.54, 0.56), ko - pd.Timedelta(hours=1), path) == 1
    d = pd.read_csv(path)
    assert len(d) == 2 and d["delta"].iloc[0] < -0.02 and np.isclose(d["mid"].iloc[1], 0.55)
    text = "\n".join(paper.news_moves_summary(path))
    assert "来自 1 场：1 场市场随后往我们这边走" in text and "往我们这边 1 个" in text


# ---------------- F1：CLV 只认有效的收盘报价；三种口径 ----------------
import numpy as np  # noqa: E402

from blpoly.betting.edge import effective_cost  # noqa: E402

F1_NOW = pd.Timestamp("2026-12-18T12:00:00Z")
F1_KO = F1_NOW + pd.Timedelta(hours=24)
F1_RES = pd.DataFrame({"league": ["BL1"], "kickoff": [F1_KO], "home": ["A"], "away": ["B"], "finished": [True], "hg": [1], "ag": [0]})


def _c(bid, ask, token="t1"):
    return pd.DataFrame([{"league": "BL1", "home": "A", "away": "B", "home_label": "A", "away_label": "B", "kickoff_utc": F1_KO,
                          "market": "A 进球 小 1.5", "pm_type": "soccer_team_totals", "outcome": "Under", "token_id": token,
                          "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": 0.50, "q_ref": 0.45, "gap_big": False,
                          "ref_book": "pinnacle", "best_bid": bid, "best_ask": ask,
                          "cost": effective_cost(ask) if ask else np.nan, "ev": 0.5 / effective_cost(ask) - 1 if ask else -1.0}])


def _scenario(tmp_path, quotes):
    """开球前 24 小时以 0.39 / 0.40 记一注，之后按 (距开球小时, 买一, 卖一) 依次扫描，再结算。返回结算后的那一行。"""
    path = tmp_path / "experimental.csv"
    assert paper.record(_c(0.39, 0.40), F1_NOW, path, q_band=(0.35, 0.65)) == 1
    for hrs, bid, ask in quotes:
        paper.record(_c(bid, ask), F1_KO - pd.Timedelta(hours=hrs), path)
    assert paper.settle(path, F1_RES, now=F1_KO + pd.Timedelta(hours=3)) == 1
    return paper.load(path).iloc[0], path


def test_clv_wide_close_is_blank(tmp_path):
    """审核复现 F1-①：收盘买一 0.10 / 卖一 0.63（第 3 行就是这样）以前记成 +133%。"""
    r, _ = _scenario(tmp_path, [(1, 0.10, 0.63)])
    assert np.isnan(r["clv"]) and (r["last_bid"], r["last_ask"]) == (0.10, 0.63)    # last_* 仍是看到的原始报价
    assert abs(r["close_hrs"] - 24) < 1e-6                                          # 有效收盘报价还是入场那一次


@pytest.mark.parametrize("bid,ask", [(None, 0.80), (0.05, None)])
def test_clv_one_sided_close_is_blank(tmp_path, bid, ask):
    r, _ = _scenario(tmp_path, [(1, bid, ask)])
    assert np.isnan(r["clv"])


def test_missing_quote_does_not_overwrite(tmp_path):
    """审核复现 F1-③：最后一次扫描没取到报价（None / None）以前会把正常报价盖掉。"""
    r, _ = _scenario(tmp_path, [(2, 0.40, 0.41), (1, None, None)])
    assert (r["last_bid"], r["last_ask"]) == (0.40, 0.41) and (r["close_bid"], r["close_ask"]) == (0.40, 0.41)
    assert abs(r["clv"] - (0.405 / r["cost"] - 1)) < 1e-3


def test_clv_needs_close_within_3_hours(tmp_path):
    r, _ = _scenario(tmp_path, [(5, 0.40, 0.41)])
    assert np.isnan(r["clv"])


def test_clv_normal_and_three_measures(tmp_path):
    r, path = _scenario(tmp_path, [(6, 0.41, 0.42), (1, 0.44, 0.46)])
    cost = r["cost"]
    assert abs(r["clv"] - (0.45 / cost - 1)) < 1e-3 and r["entry_bid"] == 0.39
    t = paper.clv_table(paper.load(path)).iloc[0]
    assert abs(t["clv_net"] - (0.45 / cost - 1)) < 1e-6
    assert abs(t["clv_gross"] - (0.45 / 0.40 - 1)) < 1e-6
    assert abs(t["clv_mid"] - (0.45 - 0.395)) < 1e-6
    text = "\n".join(paper.summary_lines(path))
    assert "有效收盘价 1 / 1 注" in text and "毛 CLV 平均 +12.5%" in text and "第一关看的口径" in text
    assert f"净 CLV 平均 {0.45 / cost - 1:+.1%}" in text


def test_old_rows_fall_back_to_valid_last_quote(tmp_path):
    """迁移前的旧行没有 close_*：退回 last_*，同样要过有效性检查。"""
    path = tmp_path / "experimental.csv"
    paper.record(_c(0.39, 0.40), F1_NOW, path, q_band=(0.35, 0.65))
    d = paper.load(path)
    d[["close_bid", "close_ask", "close_hrs"]] = np.nan
    d[["last_bid", "last_ask", "last_hrs"]] = [0.41, 0.43, 1.0]
    d.to_csv(path, index=False)
    paper.settle(path, F1_RES, now=F1_KO + pd.Timedelta(hours=3))
    r = paper.load(path).iloc[0]
    assert abs(r["clv"] - (0.42 / r["cost"] - 1)) < 1e-3


# ---------------- F20：窗口边界、各类盘口的结算盈亏、旧结构 CSV ----------------
def _one(token, spec, hrs, now=F1_NOW, ask=0.40, q=0.50, pm_type="soccer_team_totals"):
    c = effective_cost(ask)
    return {"league": "BL1", "home": "A", "away": "B", "home_label": "A", "away_label": "B", "kickoff_utc": now + pd.Timedelta(hours=hrs),
            "market": spec.label("A", "B"), "pm_type": pm_type, "outcome": "Yes", "token_id": token, "spec": spec, "q_model": q,
            "q_ref": 0.45, "gap_big": False, "ref_book": "pinnacle", "best_bid": ask - 0.01, "best_ask": ask, "cost": c, "ev": q / c - 1}


def test_window_bounds_inclusive(tmp_path):
    path = tmp_path / "experimental.csv"
    spec = MarketSpec("btts_yes")
    c = pd.DataFrame([_one(f"t{h}", spec, h, pm_type="both_teams_to_score") for h in (15.99, 16.0, 34.0, 34.01)])
    assert paper.record(c, F1_NOW, path) == 2
    assert sorted(paper.load(path)["token_id"]) == ["t16.0", "t34.0"]


@pytest.mark.parametrize("spec,score,win,push", [
    (MarketSpec("btts_yes"), (1, 1), 1.0, 0.0),
    (MarketSpec("btts_yes", negate=True), (1, 1), 0.0, 0.0),            # 双方不都进球
    (MarketSpec("team_over", 1.5, "home"), (2, 0), 1.0, 0.0),
    (MarketSpec("team_over", 1.5, "home", True), (2, 0), 0.0, 0.0),     # 主队进球 小 1.5
    (MarketSpec("team_under", 2.0, "away"), (0, 2), 0.0, 1.0),          # 整数线：走盘退本
    (MarketSpec("team_over", 1.75, "home"), (2, 0), 0.5, 0.5),          # 四分之一线：半赢
    (MarketSpec("team_over", 2.25, "away"), (0, 2), 0.0, 0.5),          # 四分之一线：半输
])
def test_settlement_pnl_by_market(tmp_path, spec, score, win, push):
    path = tmp_path / "experimental.csv"
    paper.record(pd.DataFrame([_one("t", spec, 24)]), F1_NOW, path)
    res = pd.DataFrame({"league": ["BL1"], "kickoff": [F1_KO], "home": ["A"], "away": ["B"], "finished": [True],
                        "hg": [score[0]], "ag": [score[1]]})
    assert paper.settle(path, res, now=F1_KO + pd.Timedelta(hours=2)) == 1
    r = paper.load(path).iloc[0]
    assert (r["win"], r["push"]) == (win, push)
    assert abs(r["pnl"] - (win / r["cost"] + push - 1)) < 1e-3


def test_old_structure_csv_round_trip(tmp_path):
    """旧结构（12-14 以前的 33 列）读进来再写出去：已有列逐格不变，新列在末尾、为空。"""
    path = tmp_path / "experimental.csv"
    paper.record(pd.DataFrame([_one("t1", MarketSpec("btts_yes"), 24), _one("t2", MarketSpec("team_over", 1.5, "home", True), 20)]),
                 F1_NOW, path)
    old_cols = paper.COLS[:33]
    paper.load(path)[old_cols].to_csv(path, index=False, float_format="%.4f")
    before = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = tmp_path / "resaved.csv"
    paper._save(paper.load(path), out)
    after = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(after.columns) == paper.COLS and after[old_cols].equals(before[old_cols])
    assert (after[paper.COLS[33:]] == "").all().all()


# ---------------- F22：「新闻有没有领先市场」按场算，每个盘口只算一侧；新文件 news_moves_v2.csv ----------------
def _moves_cands(ko, home, q_shift, bid, ask):
    """一场比赛 5 个二元盘口，每个盘口 Yes / No 两侧（互为镜像）= 10 个结果。"""
    rows = []
    for i, spec in enumerate([MarketSpec("btts_yes"), MarketSpec("total_over", 2.5), MarketSpec("total_over", 3.5),
                              MarketSpec("team_over", 1.5, "home"), MarketSpec("team_over", 0.5, "away")]):
        for side in (spec, spec.complement()):
            yes = not side.negate
            rows.append({"league": "BL1", "home": home, "away": "B", "kickoff_utc": ko, "market": side.label(home, "B"),
                         "pm_type": "totals", "token_id": f"{home}-{i}-{int(yes)}", "spec": side,
                         "q_model": 0.5 + (q_shift if yes else -q_shift), "best_bid": bid if yes else 1 - bid - 0.02,
                         "best_ask": ask if yes else 1 - ask + 0.02})
    return pd.DataFrame(rows)


def test_news_moves_counted_per_match(tmp_path):
    from types import SimpleNamespace

    path = tmp_path / "paper/news_moves_v2.csv"
    ko = pd.Timestamp("2026-12-20T14:30:00Z")
    pr = [SimpleNamespace(inp=SimpleNamespace(home=h, away="B"), lam_model=(1.5, 1.2), rho=-0.05, adjustments=pd.DataFrame())
          for h in ("A1", "A2")]
    for h in ("A1", "A2"):                                  # 两场；每场 10 个结果，Yes / No 互为镜像
        paper.record_news_moves(pr, _moves_cands(ko, h, 0.10, 0.45, 0.47), ko - pd.Timedelta(hours=24), path)
        paper.record_news_moves(pr, _moves_cands(ko, h, 0.10, 0.50, 0.52), ko - pd.Timedelta(hours=1), path)
    d = pd.read_csv(path)
    assert list(d.columns) == paper.MOVES_COLS_V2 and len(d) == 40
    text = "\n".join(paper.news_moves_summary(path))
    assert "来自 2 场：2 场市场随后往我们这边走" in text and "一共 10 个盘口" in text       # 每个盘口只算一侧：10 个不是 20 个


def test_news_moves_reads_old_file_too_and_keeps_old_header(tmp_path):
    from types import SimpleNamespace

    old = tmp_path / "paper/news_moves.csv"
    new = tmp_path / "paper/news_moves_v2.csv"
    ko = pd.Timestamp("2026-12-20T14:30:00Z")
    pr = [SimpleNamespace(inp=SimpleNamespace(home="A1", away="B"), lam_model=(1.5, 1.2), rho=-0.05, adjustments=pd.DataFrame())]
    old.parent.mkdir(parents=True)
    pd.DataFrame(columns=paper.MOVES_COLS).to_csv(old, index=False)                       # 旧表头的文件
    paper.record_news_moves(pr, _moves_cands(ko, "A1", 0.10, 0.45, 0.47), ko - pd.Timedelta(hours=24), old)
    assert list(pd.read_csv(old).columns) == paper.MOVES_COLS                            # 照旧表头追加，不写乱
    paper.record_news_moves(pr, _moves_cands(ko, "A1", 0.10, 0.50, 0.52), ko - pd.Timedelta(hours=1), new)
    text = "\n".join(paper.news_moves_summary(new))                                       # 两个文件合起来：前后都有报价
    assert "来自 1 场" in text and "一共 5 个盘口" in text                               # 旧文件按盘口名只留一侧
