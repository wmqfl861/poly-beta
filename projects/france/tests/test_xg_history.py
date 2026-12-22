"""历史 xG：.rds 读取（手工拼出的 R 序列化字节）、按联赛补 xG 的规则、配置。"""
import gzip
import struct

import numpy as np
import pandas as pd
import pytest

from ligue_poly.config import load_config
from ligue_poly.data import xg_history as XH
from ligue_poly.data.rds import NA_INT, rds_dataframe

I = lambda v: struct.pack(">i", v)  # noqa: E731


def _chars(s):
    b = s.encode()
    return I(9 | (8 << 12)) + I(len(b)) + b  # CHARSXP（UTF-8 标记）


def _str(*vals):
    return I(16) + I(len(vals)) + b"".join(_chars(v) if v is not None else I(9) + I(-1) for v in vals)


def _sym(name):
    return I(1) + _chars(name)


def _attrs(pairs):
    out = b""
    for tag, val in pairs:
        out += I(2 | (1 << 10)) + _sym(tag) + val
    return out + I(254)


def _rds(cols: dict, compress=False):
    """data.frame(cols) 的 R 序列化（XDR，版本 3）：整数、实数、字符、因子、日期列。"""
    body = b""
    for v in cols.values():
        body += v
    n = None
    names = list(cols)
    df = (I(19 | (1 << 8) | (1 << 9)) + I(len(cols)) + body +
          _attrs([("names", _str(*names)), ("class", _str("data.frame")),
                  ("row.names", I(13) + I(2) + I(NA_INT) + I(-3))]))
    raw = b"X\n" + I(3) + I(0x040300) + I(0x030500) + I(5) + b"UTF-8" + df
    return gzip.compress(raw) if compress else raw


def test_rds_reader_data_frame(tmp_path):
    cols = {
        "n": I(13) + I(3) + I(1) + I(NA_INT) + I(3),
        "x": I(14) + I(3) + struct.pack(">ddd", 0.5, 1.25, 2.0),
        "team": _str("Lens", None, "Nice"),
        "lg": (I(13 | (1 << 8) | (1 << 9)) + I(3) + I(1) + I(2) + I(1) +
               _attrs([("levels", _str("Ligue 1", "Ligue 2")), ("class", _str("factor"))])),
        "d": (I(14 | (1 << 8) | (1 << 9)) + I(3) + struct.pack(">ddd", 20000.0, 20001.0, 20002.0) +
              _attrs([("class", _str("Date"))])),
    }
    for compress in (False, True):
        p = tmp_path / f"t{int(compress)}.rds"
        p.write_bytes(_rds(cols, compress))
        df = rds_dataframe(p)
        assert list(df.columns) == ["n", "x", "team", "lg", "d"] and len(df) == 3
        assert df["n"].iloc[0] == 1 and np.isnan(df["n"].iloc[1])
        assert df["x"].tolist() == [0.5, 1.25, 2.0]
        assert df["team"].tolist() == ["Lens", None, "Nice"]
        assert df["lg"].tolist() == ["Ligue 1", "Ligue 2", "Ligue 1"]
        assert df["d"].iloc[0] == pd.Timestamp("2024-10-04")


def test_attach_fills_only_listed_leagues_and_keeps_current_xg(tmp_path, monkeypatch):
    hist = pd.DataFrame({"league": ["F1", "F2", "F2", "F2"], "season": [2021, 2021, 2021, 2026],
                         "date": pd.to_datetime(["2021-09-01", "2021-09-02", "2021-09-03", "2026-09-05"]),
                         "home": ["Lens", "Caen", "Paris FC", "Caen"], "away": ["Nice", "Bastia", "Metz", "Metz"],
                         "hxg": [np.nan, np.nan, np.nan, 1.7], "axg": [np.nan, np.nan, np.nan, 0.6]})
    op = pd.DataFrame({"league": ["F1", "F2", "F2"], "date": pd.to_datetime(["2021-09-01", "2021-09-04", "2026-09-05"]),
                       "home": ["Lens", "Caen", "Caen"], "away": ["Nice", "Bastia", "Metz"],
                       "hxg_op": [2.0, 1.1, 9.9], "axg_op": [0.4, 0.9, 9.9]})
    monkeypatch.setattr(XH, "fbref_matches", lambda p: op)
    for f in ("fbref_fra", "understat_l1"):
        (tmp_path / f"{f}.rds").write_bytes(b"")
    monkeypatch.setattr(XH, "understat_matches", lambda p: pd.DataFrame(
        {"league": ["F1"], "date": pd.to_datetime(["2021-09-01"]), "home": ["Lens"], "away": ["Nice"],
         "hxg_us": [1.6], "axg_us": [0.6]}))
    out = XH.attach_history_xg(hist, tmp_path, download_files=False, leagues=("F2",))
    assert np.isnan(out.loc[0, "hxg"])                       # 法甲不在名单：不补
    assert out.loc[0, "hxg_op"] == 2.0 and out.loc[0, "hxg_us"] == 1.6  # 来源列照样附上，便于研究
    assert out.loc[1, "hxg"] == 1.1 and out.loc[1, "axg"] == 0.9   # 法乙，日期差 2 天内对上
    assert np.isnan(out.loc[2, "hxg"])                       # 没有来源的比赛保持缺失
    assert out.loc[3, "hxg"] == 1.7                          # 本赛季 football-data 的 xG 优先
    both = XH.attach_history_xg(hist, tmp_path, download_files=False, leagues=("F1", "F2"))
    assert both.loc[0, "hxg"] == pytest.approx(1.8)          # 两个来源取平均


def test_config_defaults():
    c = load_config(None)["model"]
    assert c["xg_history"] == {"enabled": True, "leagues": ["F2"], "refresh_days": 30}
    assert c["split"]["F2"]["sup"]["weights"] == {"goals": 0.31, "xg": 0.5, "sot": 0.19}


def test_core_fingerprint_changes_with_core_config():
    from ligue_poly.model.residual import core_fingerprint

    cfg = load_config(None)
    a = core_fingerprint(cfg)
    assert a == core_fingerprint(load_config(None))  # 同样的配置 → 同样的指纹
    cfg["model"]["split"]["F2"]["sup"]["weights"]["xg"] = 0.35
    assert core_fingerprint(cfg) != a                # 改了核心权重 → 修正层需要重训
    cfg2 = load_config(None)
    cfg2["model"]["xg_history"]["leagues"] = ["F1", "F2"]
    assert core_fingerprint(cfg2) != a
