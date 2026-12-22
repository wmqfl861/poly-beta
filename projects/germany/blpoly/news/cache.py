"""按文章缓存大模型读取的原始事件（审核方案 F6）。

以前的缓存键是「一批 6 篇文章的 id 集合」：只要来一篇新稿，后面的分批全部错位，整队重读；同一篇文章被读两遍，
两遍的结论还不一定一样（12-13 的 Olise：一次 out / 0.5，47 分钟后 doubtful / 0.5）。现在：
- 每篇文章一个缓存文件，键 = [模型, EXTRACT_VERSION, 球队, 对手, 开球时间, 文章 id, 标题+摘要+正文的哈希]，
  文章内容改了就重读；读过、没有读出事件的文章也存（raw_events = []），不会被重读。
- 存的是校验之前的原始事件（validate_events 每次重做），所以以后改校验规则、名单当时没取到，都不用作废缓存。
- 同时存下文章本身（标题、摘要、发布时间、原始站点），以后可以离线评估提示词和思考等级（O3），不用再抓。
- 目录 data/cache/news_v3/，和旧的 data/cache/news/（整批缓存）分开；旧目录留着不删、也不再读。
- 读不了、损坏、结构不对的缓存文件一律当作没有缓存（重新读），不抛异常。写用原子写。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ..iosafe import atomic_write_text

CACHE_SUBDIR = "cache/news_v3"   # 相对 data_dir
SCHEMA = 3


def _body_hash(art) -> str:
    return hashlib.md5(f"{art.title}\n{art.summary}\n{art.text}".encode()).hexdigest()[:12]


def article_key(model, version, team, opp, kickoff, art) -> str:
    """一篇文章、给一支球队（对手、开球时间固定）读的缓存键。文章内容（标题 / 摘要 / 正文）改了，键就变。"""
    return hashlib.md5(json.dumps([model, version, team, opp, str(kickoff), art.id, _body_hash(art)]).encode()).hexdigest()


def get(cache_dir, key: str) -> list[dict] | None:
    """缓存里的原始事件列表；文件不存在、为空、损坏、结构不对一律返回 None（当作没缓存）。"""
    try:
        d = json.loads((Path(cache_dir) / f"{key}.json").read_text(encoding="utf-8"))
        ev = d.get("raw_events") if isinstance(d, dict) else None
        if not isinstance(ev, list):
            return None
        return [e for e in ev if isinstance(e, dict)]
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None


def _ts(x) -> str | None:
    return None if x is None or (isinstance(x, float) and x != x) else str(pd.Timestamp(x))


def payload(model, version, team, opp, kickoff, art, raw_events: list[dict], sec: float, batch_n: int,
            read_at: pd.Timestamp | None = None) -> dict:
    """缓存文件的内容：读取时的参数、文章本身、原始事件。sec 是这一批（batch_n 篇）读取的总秒数。"""
    read_at = read_at if read_at is not None else pd.Timestamp.now(tz="UTC")
    art_d = {"id": art.id, "url": art.url, "source": art.source, "publisher": getattr(art, "publisher", "") or "",
             "title": art.title, "summary": art.summary, "published": _ts(art.published)}
    if art.text:
        art_d["text"] = art.text
    return {"v": SCHEMA, "model": model, "version": version, "team": team, "opp": opp, "kickoff": str(kickoff),
            "read_at": read_at.isoformat(), "sec": round(float(sec), 2), "batch_n": int(batch_n), "article": art_d,
            "raw_events": list(raw_events)}


def put(cache_dir, key: str, data: dict) -> None:
    atomic_write_text(Path(cache_dir) / f"{key}.json", json.dumps(data, ensure_ascii=False, default=str))
