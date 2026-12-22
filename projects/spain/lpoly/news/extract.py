"""用大模型从西语新闻里抽取结构化事实（只抽取、不定价），并核对原文证据。"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone

from ..storage import Store, now_iso
from ..teams import TeamRegistry
from ..util.text import contains_fuzzy, norm
from .llm import LLMClient, LLMError
from .sources import Article

log = logging.getLogger(__name__)

STATUSES = {"out", "suspended", "doubtful", "rotation_risk", "returning", "available", "confirmed_starter", "benched"}
ROLES = {"key", "starter", "rotation", "fringe", "unknown"}
EVENT_TYPES = {"coach_change", "coach_under_pressure", "dressing_room_conflict", "financial_problems",
               "high_motivation", "low_motivation", "heavy_rotation_expected", "travel_or_schedule_issue",
               "weather_or_pitch", "other"}

SYSTEM_PROMPT = """You are a careful football (soccer) news analyst. You read Spanish sports news about LaLiga and \
LaLiga Hypermotion (Segunda División) teams and extract ONLY facts that the text states explicitly. \
Never guess, never use outside knowledge, never output match-result probabilities.

Return ONE JSON object with exactly this schema:
{
  "facts": [
    {"article_id": "<id from the input>",
     "team": "<one of the allowed team names, written exactly as given>",
     "player": "<player name as written in the article>",
     "status": "out|suspended|doubtful|rotation_risk|returning|available|confirmed_starter|benched",
     "reason": "injury|suspension|illness|rotation|personal|national_team|tactical|unknown",
     "role": "key|starter|rotation|fringe|unknown",
     "expected_return": "<YYYY-MM-DD or null>",
     "applies_to_next_match": true,
     "confidence": 0.0,
     "evidence": "<verbatim quote from the article, max 25 words>"}
  ],
  "team_events": [
    {"article_id": "<id>", "team": "<allowed team name>",
     "type": "coach_change|coach_under_pressure|dressing_room_conflict|financial_problems|high_motivation|low_motivation|heavy_rotation_expected|travel_or_schedule_issue|weather_or_pitch|other",
     "direction": "positive|negative|neutral",
     "magnitude": "small|medium|large",
     "confidence": 0.0,
     "evidence": "<verbatim quote, max 25 words>"}
  ]
}

Rules:
- status: out = will miss the next league match (injury, illness, personal); suspended = banned for it; \
doubtful = explicitly in doubt ("duda", "tocado", "en el aire", "no está descartado"); rotation_risk = likely rested \
or benched by the coach; returning = back in training or back in the squad after an absence; available = explicitly fit \
or included in the official squad list ("convocatoria"); confirmed_starter / benched = only from an official line-up.
- role: key = captain, top scorer, undisputed starter or described as essential; starter = regular starter; \
rotation = rotation player; fringe = rarely plays; unknown if the text does not say.
- confidence: how clearly the article states it. Rumour, "podría", "apunta a" -> 0.3-0.5. Coach or club statement, \
medical report, official squad list -> 0.8-1.0.
- applies_to_next_match: false when the fact is about a past match only, or the player is back before the next match.
- evidence must be copied word for word from the article (Spanish, not translated).
- Use only the allowed team names. Ignore other teams. Negations matter: "no es baja" means NOT out.
- Official squad list ("convocatoria", "lista de convocados", "los convocados"): if an article gives a team's full \
squad list for the next match, report every player from that team's "Regular starters" list (given below the match) \
who is NOT in the squad list as status=out, reason=not_in_squad, confidence 0.9, evidence = the words that introduce \
the list (e.g. "la lista de convocados"). Report regular starters who are in the list and were described elsewhere as \
doubtful or injured as status=available (confidence 0.9). Do not report other players in the list.
- Club medical report ("parte médico") and coach statements in a press conference ("rueda de prensa") count as \
official: confidence 0.8-1.0. Fantasy / betting previews that only guess a line-up: confidence at most 0.5.
- Match each player to the "Regular starters" spelling when it is clearly the same person; otherwise write the name \
as in the article.
- If nothing relevant, return {"facts": [], "team_events": []}."""


def build_user_prompt(teams: list[str], match_desc: str, today: str, articles: list[Article],
                      chars_per_article: int = 1800, regulars: dict[str, list[str]] | None = None) -> str:
    lines = [f"Allowed teams: {json.dumps(teams, ensure_ascii=False)}",
             f"Next league match: {match_desc}", f"Today (UTC): {today}"]
    for t in teams:
        if regulars and regulars.get(t):
            lines.append(f"Regular starters of {t} (recent league matches): {', '.join(regulars[t])}")
    lines += ["", "Articles:"]
    for a in articles:
        pub = a.published.strftime("%Y-%m-%dT%H:%MZ") if a.published else "unknown"
        lines.append(f"### article_id: {a.id} | source: {a.domain or a.source} | published: {pub}")
        lines.append(f"Title: {a.title}")
        body = a.body(chars_per_article)
        if body and body != a.title:
            lines.append(f"Text: {body}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- P3-1 预筛
# 名单 / 伤病报告 / 换帅类关键词：命中就交给大模型（不管有没有提到球员名字）
SQUAD_KEYWORDS = re.compile(r"convocatoria|convocad|lista de|parte m[eé]dico|destitu|cesad|nuevo (t[eé]cnico|entrenador)", re.I)
# 太常见、不能用来判断“提到了本队球员”的词
COMMON_NAME_TOKENS = {
    "real", "club", "juan", "jose", "luis", "carlos", "david", "pablo", "sergio", "javier", "alex", "dani", "marc",
    "santi", "diego", "jorge", "angel", "martin", "garcia", "lopez", "perez", "gomez", "sanchez", "rodriguez",
    "fernandez", "gonzalez", "martinez", "hernandez", "ruiz", "diaz", "moreno", "munoz", "alvarez", "romero",
    "navarro", "torres", "dominguez", "vazquez", "ramos", "gil", "serrano", "blanco", "molina", "morales", "suarez",
    "ortega", "delgado", "castro", "ortiz", "rubio", "marin", "sanz", "iglesias", "nunez", "medina", "garrido"}


def squad_tokens(names: list[str]) -> set[str]:
    """本队本赛季出过场球员名字里的词（归一化后长度不少于 4，去掉常见姓名）。"""
    out = set()
    for n in names or []:
        for t in norm(n).split():
            if len(t) >= 4 and t not in COMMON_NAME_TOKENS:
                out.add(t)
    return out


def prefilter_keep(a: Article, tokens: set[str]) -> bool:
    """文章（标题 + 摘要 + 正文）提到本队本赛季出过场的球员，或者有名单 / 伤病报告 / 换帅类关键词，才交给大模型。"""
    hay = f"{a.title} {a.summary} {a.text}"
    if SQUAD_KEYWORDS.search(hay):
        return True
    return bool(tokens) and bool(set(norm(hay).split()) & tokens)


# 大名单保险（decisions_20261215.md 第 2 项第二步第 2 点）：同一篇文章给同一支球队判了这么多个“不在大名单”
# （status=out 且 reason 以 not_in_squad 开头）时，这些事实全部丢弃。官网会发女足、B 队、青年队的大名单
# （12-12 马拉加官网“Previa y convocatoria del #AlmeríaMálaga”是女足的），按提示词大模型会把男队所有不在名单里的
# 常规首发都报成缺阵。到 12-15 为止库里同一篇文章最多判过 4 个。
SQUAD_GUARD_MIN = 6


def _not_in_squad(row: dict) -> bool:
    return row.get("status") == "out" and str(row.get("reason") or "").strip().lower().startswith("not_in_squad")


class Extractor:
    def __init__(self, llm: LLMClient, store: Store, registry: TeamRegistry, tier_fn,
                 batch_size: int = 5, batch_titles: int | None = None, batch_fulltext: int | None = None,
                 batch_chars: int = 6000, squad_guard: int | None = SQUAD_GUARD_MIN):
        """batch_titles / batch_fulltext 都给定时按长度分批（P3-1）：只有标题和摘要的每批最多 batch_titles 篇，
        有正文的每批最多 batch_fulltext 篇且不超过约 batch_chars 字符；否则沿用每批固定 batch_size 篇。
        squad_guard：大名单保险的门槛（同一篇文章、同一支球队的“不在大名单”达到这么多就全部丢弃；0 / None = 不检查）。"""
        self.llm = llm
        self.store = store
        self.reg = registry
        self.tier = tier_fn
        self.batch = batch_size
        self.batch_titles = batch_titles
        self.batch_fulltext = batch_fulltext
        self.batch_chars = batch_chars
        self.squad_guard = squad_guard
        self.guard_hits: list[dict] = []     # 大名单保险触发的记录（文章、球队、丢掉几条）

    def batches(self, todo: list[Article]) -> list[list[Article]]:
        if not (self.batch_titles and self.batch_fulltext):
            return [todo[i:i + self.batch] for i in range(0, len(todo), self.batch)]
        heads = [a for a in todo if not (a.text or "").strip()]
        fulls = [a for a in todo if (a.text or "").strip()]
        out = [heads[i:i + self.batch_titles] for i in range(0, len(heads), self.batch_titles)]
        cur, size = [], 0
        for a in fulls:
            n = len(a.body(1800))
            if cur and (len(cur) >= self.batch_fulltext or size + n > self.batch_chars):
                out.append(cur)
                cur, size = [], 0
            cur.append(a)
            size += n
        if cur:
            out.append(cur)
        return out

    def mark_skipped(self, pairs: list[tuple[str, str]]) -> int:
        """预筛掉的 (文章, 球队) 记进 extracted（model = "prefilter-skip"），以后不再考虑。"""
        from contextlib import nullcontext
        tx = getattr(self.store, "transaction", None)
        with (tx() if tx else nullcontext()):
            for aid, team in pairs:
                self.store.insert("extracted", {"article_id": aid, "team": team, "model": "prefilter-skip",
                                                "created": now_iso()}, or_ignore=True)
        return len(pairs)

    def _already(self, art_id: str, team: str) -> bool:
        r = self.store.query("SELECT 1 FROM extracted WHERE article_id=? AND team=?", (art_id, team))
        return bool(r)

    def run_team(self, team: str, opponent: str | None, match_desc: str, articles: list[Article]) -> dict:
        teams = [team] + ([opponent] if opponent else [])
        return self.run_matches([(teams, match_desc, {team: articles})])[" vs ".join(teams)]

    def run_matches(self, jobs: list[tuple[list[str], str, dict[str, list[Article]]]]) -> dict[str, dict]:
        """jobs = [(两队名单, 比赛描述, {球队: 该队采集到的文章})]，返回 {"主队 vs 客队": 统计}。

        同一场比赛两队的文章合并去重后一起处理：赛前前瞻、大名单这类文章往往同时出现在两队的新闻里，
        这样一篇文章每场只调用一次大模型。所有批次的提示词先准备好，再一起交给大模型
        （LLMClient 会并发处理），最后在主线程写库。
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        stats: dict[str, dict] = {}
        plan = []                       # (场次, 两队, 这一批文章, 提示词)
        claimed: set[tuple[str, str]] = set()
        for job in jobs:
            teams, match_desc, by_team = job[:3]
            regulars = job[3] if len(job) > 3 else None
            label = " vs ".join(teams)
            st = stats.setdefault(label, {"articles": 0, "facts": 0, "verified": 0, "events": 0, "errors": 0})
            need: dict[str, Article] = {}
            for t, arts in by_team.items():
                for a in arts:
                    if a.id not in need and (a.id, t) not in claimed and not self._already(a.id, t):
                        need[a.id] = a
            claimed.update((aid, t) for aid in need for t in teams)
            todo = list(need.values())
            st["articles"] += len(todo)
            for chunk in self.batches(todo):
                plan.append((label, teams, chunk, build_user_prompt(teams, match_desc, today, chunk,
                                                                    regulars=regulars)))
        if not plan:
            return stats
        if hasattr(self.llm, "chat_json_many"):
            results = self.llm.chat_json_many([(SYSTEM_PROMPT, prompt) for *_, prompt in plan])
        else:                           # 测试 / 演示用的简易模型只有 chat_json
            results = []
            for *_, prompt in plan:
                try:
                    out, model = self.llm.chat_json(SYSTEM_PROMPT, prompt)
                    results.append((out, model, None))
                except LLMError as e:
                    results.append((None, None, e))
        failed, first_err = 0, None
        for (label, teams, chunk, _), (out, model, err) in zip(plan, results):
            if err is not None:         # 不标记为已处理，下次运行会重试
                failed += 1
                first_err = first_err or f"{label}：{err}"
                log.debug("抽取失败（%s）：%s", label, err)
                stats[label]["errors"] += 1
                continue
            self._store(out or {}, model, teams, chunk, stats[label])
        if failed:
            log.warning("有 %d/%d 批新闻抽取失败，下次运行会重试。第一条原因：%s", failed, len(plan), first_err)
        return stats

    def _store(self, out: dict, model: str, allowed: list[str], chunk: list[Article], st: dict) -> None:
        tx = getattr(self.store, "transaction", None)
        if tx is None:
            return self._store_rows(out, model, allowed, chunk, st)
        with tx():                       # P3-3：一批一次提交
            self._store_rows(out, model, allowed, chunk, st)

    def _squad_guard(self, rows: list[dict], by_id: dict, st: dict) -> list[dict]:
        """大名单保险：同一篇文章给同一支球队判了 squad_guard 个或更多“不在大名单”时，把这些事实全部丢掉并打 warning。"""
        if not self.squad_guard:
            return rows
        from collections import Counter
        cnt = Counter((r["article_id"], r["team"]) for r in rows if _not_in_squad(r))
        bad = {k: n for k, n in cnt.items() if n >= self.squad_guard}
        if not bad:
            return rows
        for (aid, team), n in bad.items():
            a = by_id.get(aid)
            log.warning("大名单保险：一篇文章给 %s 判了 %d 个“不在大名单”，全部丢弃（多半是女足 / B 队 / 青年队的名单）：%s（%s）",
                        team, n, a.title if a else aid, a.url if a else "")
            self.guard_hits.append({"article_id": aid, "team": team, "n": n, "title": a.title if a else "",
                                    "url": a.url if a else "", "domain": a.domain if a else ""})
        st["guard_dropped"] = st.get("guard_dropped", 0) + sum(bad.values())
        return [r for r in rows if not (_not_in_squad(r) and (r["article_id"], r["team"]) in bad)]

    def _store_rows(self, out: dict, model: str, allowed: list[str], chunk: list[Article], st: dict) -> None:
        by_id = {a.id: a for a in chunk}
        rows = [r for r in (self._clean_fact(f, by_id, allowed, model) for f in out.get("facts", []) or []) if r]
        for row in self._squad_guard(rows, by_id, st):
            self.store.insert("facts", row)
            st["facts"] += 1
            st["verified"] += row["verified"]
        for e in out.get("team_events", []) or []:
            row = self._clean_event(e, by_id, allowed)
            if row:
                self.store.insert("team_events", row)
                st["events"] += 1
        for a in chunk:
            self.store.insert("articles", {
                "id": a.id, "url": a.url, "title": a.title, "summary": a.summary[:2000], "text": a.text[:8000],
                "source": a.source, "domain": a.domain, "tier": self.tier(a.domain),
                "published": a.published.isoformat() if a.published else None, "fetched": now_iso(),
                "teams": a.teams}, or_ignore=True)
            for t in allowed:
                self.store.insert("extracted", {"article_id": a.id, "team": t, "model": model,
                                                "created": now_iso()}, or_ignore=True)

    def _team(self, name: str | None, allowed: list[str]) -> str | None:
        c = self.reg.canon(name or "", strict=False)
        return c if c in allowed else None

    def _clean_fact(self, f: dict, by_id: dict, allowed: list[str], model: str) -> dict | None:
        a = by_id.get(str(f.get("article_id", "")))
        team = self._team(f.get("team"), allowed)
        status = str(f.get("status", "")).strip().lower()
        player = (f.get("player") or "").strip()
        if not a or not team or status not in STATUSES or not player:
            return None
        if f.get("applies_to_next_match") is False:
            return None
        role = str(f.get("role", "unknown")).lower()
        role = role if role in ROLES else "unknown"
        try:
            conf = min(max(float(f.get("confidence", 0.5)), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.5
        evidence = (f.get("evidence") or "").strip()
        haystack = f"{a.title} {a.summary} {a.text}"
        verified = int(bool(evidence) and contains_fuzzy(haystack, evidence))
        return {"article_id": a.id, "team": team, "player": player, "status": status,
                "reason": str(f.get("reason", "unknown"))[:30], "role": role,
                "expected_return": f.get("expected_return"), "confidence": conf, "evidence": evidence[:400],
                "verified": verified, "tier": self.tier(a.domain),
                "published": (a.published or datetime.now(timezone.utc)).isoformat(),
                "source_url": a.url, "model": model, "created": now_iso()}

    def _clean_event(self, e: dict, by_id: dict, allowed: list[str]) -> dict | None:
        a = by_id.get(str(e.get("article_id", "")))
        team = self._team(e.get("team"), allowed)
        typ = str(e.get("type", "")).lower()
        if not a or not team or typ not in EVENT_TYPES:
            return None
        direction = str(e.get("direction", "neutral")).lower()
        magnitude = str(e.get("magnitude", "small")).lower()
        if direction not in ("positive", "negative", "neutral") or magnitude not in ("small", "medium", "large"):
            return None
        try:
            conf = min(max(float(e.get("confidence", 0.5)), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.5
        evidence = (e.get("evidence") or "").strip()
        verified = int(bool(evidence) and contains_fuzzy(f"{a.title} {a.summary} {a.text}", evidence))
        return {"article_id": a.id, "team": team, "type": typ, "direction": direction, "magnitude": magnitude,
                "confidence": conf, "evidence": evidence[:400], "verified": verified, "tier": self.tier(a.domain),
                "published": (a.published or datetime.now(timezone.utc)).isoformat(), "source_url": a.url,
                "created": now_iso()}
