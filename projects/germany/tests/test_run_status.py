"""F18：失败要看得见（报告顶部「本次运行状态」）、逐场隔离、报告分段保护、最小报告、纸面记录的 inputs 列。"""
import pandas as pd
import pytest

import e2e_helpers as E
from blpoly.runstatus import RunStatus


def test_runstatus_lines_and_grouping():
    s = RunStatus()
    assert s.lines()[-1] == "- 全部数据源正常。"
    s.add("warn", "DFB 停赛页", "失败：timeout")
    s.add("warn", "DFB 停赛页", "失败：timeout")                     # 重复只记一次
    s.add("error", "特征模型", "退回 DC")
    for t in ("A", "B", "C", "D"):
        s.add("warn", f"Google News {t}", "失败：429")
    s.add("info", "x", "apiKey=SECRET123456 不应出现")
    text = "\n".join(s.lines())
    assert text.index("【错误】特征模型") < text.index("【警告】DFB 停赛页")    # 错误排在最前
    assert "Google News 共 4 处" in text and "SECRET123456" not in text


def test_ligainsider_failure_is_reported(tmp_path, monkeypatch):
    import blpoly.data.ligainsider as li

    def boom(*a, **k):
        raise ConnectionError("模拟：LigaInsider 打不开")

    monkeypatch.setattr(li, "fetch_teams", boom)
    # 新闻读取关掉（不联网），但 LigaInsider 照常走（它只看 --no-news）
    r = E.run(tmp_path, monkeypatch, news=True, extra_cfg="adjustments: {news: {enabled: false}}\n", ask=0.20,
              hours_to_kickoff=24)
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    head = rep.split("## 下注建议")[0]
    assert "## 本次运行状态" in head and "LigaInsider 缺阵名单" in head and "LigaInsider 打不开" in head
    assert "## 试验性：双方都进球、单队进球数" in rep and "## 试验性清单的纸面记录" in rep
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert len(q) == 16                                                  # 其余照常：2 场 × 4 个市场 × 2 个结果
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert len(d) > 0 and set(d["inputs"]) == {"odds=none;li=fail;news=off;book=book"}


def test_one_match_failing_does_not_stop_the_other(tmp_path, monkeypatch):
    def patch(mod):
        real = mod.price_match

        def flaky(inp, *a, **k):
            if inp.home == "Team00":
                raise ValueError("模拟：这场定价出错")
            return real(inp, *a, **k)

        monkeypatch.setattr(mod, "price_match", flaky)

    r = E.run(tmp_path, monkeypatch, patch=patch)
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert set(q["home"]) == {"Team04"}
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "【错误】定价 Team00 vs Team01" in rep and "这场定价出错" in rep


def test_broken_section_and_inputs(tmp_path, monkeypatch):
    from blpoly import paper

    monkeypatch.setattr(paper, "news_moves_summary", lambda *a, **k: 1 / 0)
    r = E.run(tmp_path, monkeypatch, ask=0.20, extra_cfg="sim: {enabled: true}\n")
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "## 新闻有没有领先市场\n\n（这一段生成失败，见日志）" in rep and "ZeroDivisionError" in rep
    assert "## 试验性清单的纸面记录" in rep and "## 模拟账户" in rep           # 其他段照常
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert set(d["inputs"]) == {"odds=none;li=off;news=off;book=book"}
    s = pd.read_csv(r.dir / "data/paper/sim_trades.csv")
    assert len(s) > 0 and s["inputs"].str.startswith("odds=none;li=off;news=off;book=").all()


def test_gamma_quotes_are_marked_in_inputs(tmp_path, monkeypatch):
    """订单簿全没取到，报价退回 Gamma 摘要报价：纸面记录照记，但 inputs 里标 book=gamma。"""
    r = E.run(tmp_path, monkeypatch, books_fn=lambda toks, n: {}, gamma=(0.18, 0.20))
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert len(q) == 16
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert len(d) > 0 and d["inputs"].str.endswith("book=gamma").all()


def test_write_report_crash_leaves_minimal_report(tmp_path, monkeypatch):
    def patch(mod):
        monkeypatch.setattr(mod, "write_report", lambda *a, **k: (_ for _ in ()).throw(KeyError("模拟：报告写到一半出错")))

    with pytest.raises(KeyError):
        E.run(tmp_path, monkeypatch, patch=patch)
    rep = E.latest(tmp_path, "*_report.md").read_text(encoding="utf-8")
    assert rep.startswith("# 比赛日报告 ") and "## 本次运行状态" in rep and "【错误】运行中断：KeyError" in rep
    assert "最小报告" in rep
