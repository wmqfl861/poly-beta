"""读取 R 的 .rds 文件（只读数据框需要的部分），纯 Python，不依赖 R / pyreadr。

支持：XDR 二进制格式（版本 2、3），gzip / bzip2 / xz 压缩或不压缩；向量（逻辑、整数、实数、字符、列表）、
属性、配对列表、符号与引用、ALTREP（紧凑整数/实数序列、wrap_*、deferred_string）。
数据框（含 tibble）转成 pandas.DataFrame：因子转成字符，Date 转成日期，POSIXct 转成 UTC 时间。
"""
from __future__ import annotations

import bz2
import gzip
import lzma
import struct
from pathlib import Path

import numpy as np
import pandas as pd

NA_INT = -2147483648


class RObj:
    __slots__ = ("type", "value", "attrs")

    def __init__(self, type_: int, value, attrs: dict | None = None):
        self.type, self.value, self.attrs = type_, value, attrs or {}

    def cls(self) -> list[str]:
        c = self.attrs.get("class")
        return list(c.value) if isinstance(c, RObj) else []


class _Reader:
    def __init__(self, data: bytes):
        self.b, self.i, self.refs = data, 0, []

    def int(self) -> int:
        v = struct.unpack_from(">i", self.b, self.i)[0]
        self.i += 4
        return v

    def length(self) -> int:
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def ints(self, n: int) -> np.ndarray:
        a = np.frombuffer(self.b, dtype=">i4", count=n, offset=self.i).astype(np.int64)
        self.i += 4 * n
        return a

    def reals(self, n: int) -> np.ndarray:
        a = np.frombuffer(self.b, dtype=">f8", count=n, offset=self.i).astype(np.float64)
        self.i += 8 * n
        return a

    def charsxp(self, flags: int):
        n = self.int()
        if n == -1:
            return None
        s = self.b[self.i:self.i + n]
        self.i += n
        return s.decode("utf-8", errors="replace")

    def attrs_from(self, pl) -> dict:
        out = {}
        for tag, val in (pl or []):
            out[tag] = val
        return out

    def item(self):
        flags = self.int()
        t = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if t == 254:  # NILVALUE
            return None
        if t in (242, 241, 253, 252, 251, 250):  # 各种特殊环境/值
            return RObj(t, None)
        if t == 255:  # REFSXP
            idx = flags >> 8
            if idx == 0:
                idx = self.int()
            return self.refs[idx - 1]
        if t in (247, 248, 249):  # PERSISTSXP / PACKAGESXP / NAMESPACESXP
            self.int()
            n = self.int()
            names = [self.item() for _ in range(n)]
            obj = RObj(t, names)
            self.refs.append(obj)
            return obj
        if t == 1:  # SYMSXP
            name = self.item()
            obj = RObj(1, name if isinstance(name, str) else getattr(name, "value", name))
            self.refs.append(obj)
            return obj
        if t == 4:  # ENVSXP
            obj = RObj(4, None)
            self.refs.append(obj)
            self.int()  # locked
            enclos, frame, hashtab, attr = self.item(), self.item(), self.item(), self.item()
            obj.value = {"frame": frame, "hashtab": hashtab}
            return obj
        if t in (2, 6, 3, 5, 17, 240, 239):  # 配对列表、语言对象、闭包、promise、DOTSXP
            items = []
            attrs = {}
            while True:
                if has_attr:
                    attrs.update(self.attrs_from(self.item()))
                tag = self.item() if has_tag else None
                car = self.item()
                items.append((tag.value if isinstance(tag, RObj) else tag, car))
                nflags = struct.unpack_from(">i", self.b, self.i)[0]
                nt = nflags & 0xFF
                if nt in (2, 6, 239, 240):
                    self.i += 4
                    has_attr, has_tag = bool(nflags & (1 << 9)), bool(nflags & (1 << 10))
                    continue
                cdr = self.item()
                if cdr is not None and isinstance(cdr, list):
                    items.extend(cdr)
                break
            return items if t in (2, 239) else RObj(t, items, attrs)
        if t == 9:  # CHARSXP
            return self.charsxp(flags)
        if t == 238:  # ALTREP
            info, state, attr = self.item(), self.item(), self.item()
            cls = info[0][1].value if isinstance(info, list) else None
            obj = self._altrep(cls, state)
            if attr:
                obj.attrs = self.attrs_from(attr)
            return obj
        if t in (10, 13):
            n = self.length()
            v = self.ints(n)
        elif t == 14:
            n = self.length()
            v = self.reals(n)
        elif t == 15:
            n = self.length()
            r = self.reals(2 * n)
            v = r[0::2] + 1j * r[1::2]
        elif t == 16:
            n = self.length()
            v = [self.item() for _ in range(n)]
        elif t in (19, 20):
            n = self.length()
            v = [self.item() for _ in range(n)]
        elif t == 24:
            n = self.length()
            v = self.b[self.i:self.i + n]
            self.i += n
        elif t == 25:  # S4
            v = None
        else:
            raise ValueError(f"不支持的 R 类型 {t}（位置 {self.i}）")
        obj = RObj(t, v)
        if has_attr:
            obj.attrs = self.attrs_from(self.item())
        return obj

    def _altrep(self, cls, state):
        if cls == "compact_intseq":
            n, start, step = (state.value.tolist() if isinstance(state, RObj) else state)[:3]
            return RObj(13, (start + step * np.arange(int(n))).astype(np.int64))
        if cls == "compact_realseq":
            n, start, step = state.value.tolist()[:3]
            return RObj(14, start + step * np.arange(int(n), dtype=float))
        if cls and cls.startswith("wrap_"):
            return state.value[0] if isinstance(state, RObj) else state[0][1]
        if cls == "deferred_string":
            arg = state[0][1] if isinstance(state, list) else state.value[0]
            vals = arg.value
            if arg.type == 13:
                return RObj(16, [None if x == NA_INT else str(int(x)) for x in vals])
            return RObj(16, [None if np.isnan(x) else (str(int(x)) if float(x).is_integer() else repr(float(x)))
                             for x in vals])
        raise ValueError(f"不支持的 ALTREP 类 {cls}")


def read_rds(path: str | Path):
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        raw = lzma.decompress(raw)
    if raw[:2] != b"X\n":
        raise ValueError("只支持 XDR 格式的 .rds")
    r = _Reader(raw)
    r.i = 2
    version = r.int()
    r.int(), r.int()
    if version == 3:
        n = r.int()
        r.i += n
    return r.item()


def _column(obj: RObj):
    if obj is None:
        return None
    cls = obj.cls()
    v = obj.value
    if obj.type in (13, 10) and "factor" in cls:
        levels = obj.attrs["levels"].value
        return pd.Series([None if x == NA_INT else levels[int(x) - 1] for x in v], dtype=object)
    if obj.type == 10:
        return pd.Series([None if x == NA_INT else bool(x) for x in v], dtype=object)
    if obj.type == 13:
        a = np.where(v == NA_INT, np.nan, v)
        return pd.Series(a) if np.isnan(a).any() else pd.Series(v)
    if obj.type == 14:
        if "Date" in cls:
            return pd.to_datetime(pd.Series(v), unit="D", origin="1970-01-01", errors="coerce")
        if "POSIXct" in cls:
            return pd.to_datetime(pd.Series(v), unit="s", utc=True, errors="coerce")
        return pd.Series(v)
    if obj.type == 16:
        return pd.Series(v, dtype=object)
    if obj.type == 19:
        return pd.Series([_column(x) if isinstance(x, RObj) else x for x in v], dtype=object)
    return pd.Series(v)


def rds_dataframe(path: str | Path) -> pd.DataFrame:
    """.rds 里的数据框（data.frame / tibble）→ pandas.DataFrame。"""
    obj = read_rds(path)
    if not isinstance(obj, RObj) or obj.type != 19:
        raise ValueError(".rds 里不是数据框")
    names = obj.attrs["names"].value
    cols = {n: _column(c) for n, c in zip(names, obj.value)}
    return pd.DataFrame(cols)
