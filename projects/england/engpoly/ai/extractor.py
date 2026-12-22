"""新闻 → 结构化事实：调用大模型、校验证据、匹配球员名、缓存结果。"""
from __future__ import annotations

import difflib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass

from pydantic import ValidationError

from engpoly.ai.llm import LLMClient, LLMError
from engpoly.ai.prompts import SYSTEM, build_user_prompt
from engpoly.ai.schemas import Extraction
from engpoly.storage import DB, utcnow_iso

log = logging.getLogger(__name__)


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[“”\"'‘’`]", "", s)
    s = re.sub(r"[^a-z0-9%\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def verify_evidence(evidence: str, text: str, min_ratio: float = 0.85) -> bool:
    """证据句必须出现在原文里：归一化后是子串，或与原文某个同长度窗口的相似度 ≥ min_ratio。"""
    ev, tx = _norm_text(evidence), _norm_text(text)
    if len(ev) < 12:
        return False
    if ev in tx:
        return True
    words_ev = ev.split()
    words_tx = tx.split()
    n = len(words_ev)
    if n == 0 or len(words_tx) < n:
        return False
    best = 0.0
    step = max(1, n // 4)
    for k in range(0, len(words_tx) - n + 1, step):
        window = " ".join(words_tx[k:k + n])
        r = difflib.SequenceMatcher(None, ev, window).ratio()
        if r > best:
            best = r
            if best >= min_ratio:
                return True
    return False


def match_player(name: str, roster: list[str], cutoff: float = 0.82) -> str | None:
    """把文章里的球员名对到名单：全名、姓氏、模糊匹配依次尝试。"""
    if not roster:
        return None
    n = _norm_text(name)
    norm = {_norm_text(r): r for r in roster}
    if n in norm:
        return norm[n]
    # 名单里的名字是文章名的一部分（如 FPL 的 web_name 只有姓）或反之
    surname = n.split()[-1] if n.split() else n
    cands = [r for k, r in norm.items() if k == surname or k.split()[-1:] == [surname] or n.endswith(" " + k)]
    if len(cands) == 1:
        return cands[0]
    close = difflib.get_close_matches(n, list(norm), n=1, cutoff=cutoff)
    return norm[close[0]] if close else None


@dataclass
class ArticleIn:
    news_id: str
    team: str
    opponent: str
    kickoff_utc: str
    source: str
    published_utc: str
    title: str
    body: str


class NewsExtractor:
    def __init__(self, llm: LLMClient, db: DB | None = None, evidence_min_ratio: float = 0.85):
        self.llm = llm
        self.db = db
        self.min_ratio = evidence_min_ratio

    def _cached(self, news_id: str, team: str) -> Extraction | None:
        if self.db is None:
            return None
        df = self.db.query("SELECT payload FROM extractions WHERE news_id=? AND team=?", (news_id, team))
        if df.empty:
            return None
        try:
            return Extraction.model_validate(json.loads(df["payload"].iloc[0]))
        except (ValidationError, json.JSONDecodeError):
            return None

    def extract(self, art: ArticleIn, roster: list[tuple[str, str]], strict_roster: bool = True) -> Extraction:
        """strict_roster=False（英冠用 ESPN 名单，可能缺新援）：对得上名单就统一写法，对不上也保留。"""
        cached = self._cached(art.news_id, art.team)
        if cached is not None:
            return cached
        user = build_user_prompt(art.team, art.opponent, art.kickoff_utc, roster, art.source,
                                 art.published_utc, art.title, art.body)
        failed = False
        try:
            raw = self.llm.chat_json(SYSTEM, user)
            ext = Extraction.model_validate(raw if isinstance(raw, dict) else {})
        except (LLMError, ValidationError, ValueError) as exc:
            log.warning("抽取失败（%s）：%s", art.title[:60], exc)
            ext = Extraction(team=art.team, relevant=False)
            failed = True
        ext, dropped = self.validate(ext, art, [n for n, _ in roster], strict=strict_roster)
        if self.db is not None and not failed:  # 失败（超时、限流）不缓存，下次运行会重试
            self.db.insert_rows("extractions", [{
                "news_id": art.news_id, "team": art.team, "model": self.llm.model,
                "payload": ext.model_dump(), "n_players": len(ext.player_updates),
                "n_events": len(ext.team_events), "n_dropped": dropped, "created_utc": utcnow_iso()}], replace=True)
        return ext

    def validate(self, ext: Extraction, art: ArticleIn, roster_names: list[str],
                 strict: bool = True) -> tuple[Extraction, int]:
        """丢掉证据对不上原文、或球员不在名单里的条目。名单为空时只校验证据；strict=False 时不在名单也保留。"""
        full_text = f"{art.title}\n{art.body}"
        keep_p, keep_e, dropped = [], [], 0
        for pu in ext.player_updates:
            if not verify_evidence(pu.evidence, full_text, self.min_ratio):
                dropped += 1
                continue
            if roster_names:
                hit = match_player(pu.player_name, roster_names)
                if hit is None and strict:
                    dropped += 1
                    continue
                pu.player_name = hit or pu.player_name
            keep_p.append(pu)
        for ev in ext.team_events:
            if verify_evidence(ev.evidence, full_text, self.min_ratio):
                keep_e.append(ev)
            else:
                dropped += 1
        ext.player_updates, ext.team_events = keep_p, keep_e
        ext.team = art.team
        return ext, dropped
