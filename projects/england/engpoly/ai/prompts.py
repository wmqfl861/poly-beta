"""新闻抽取提示词。新闻多为英文，提示词用英文能让各家模型的结构化输出更稳定。"""
from __future__ import annotations

SYSTEM = """You are a meticulous football (soccer) news analyst. You extract ONLY facts that are stated
in the article about one specific team's upcoming match. You never guess, never use outside knowledge,
and never output probabilities of match results.

Return ONLY one JSON object with this exact structure:
{
  "team": "<team name as given>",
  "relevant": true | false,              // false if the article has no information about this team's
                                         // player availability, lineup or team situation
  "player_updates": [
    {
      "player_name": "<full name exactly as written in the article>",
      "status": "out" | "doubtful" | "likely" | "fit" | "suspended" | "returning",
      "play_probability": <0..1 or null>, // only if the article implies it (e.g. "50-50", "touch and go" = 0.5)
      "reason": "injury" | "illness" | "suspension" | "international" | "personal" | "rest" | "unknown",
      "importance": "key" | "regular" | "rotation" | "fringe" | "unknown",
      "out_duration": "new" | "recent" | "long_term" | "unknown",  // long_term = absent 4+ weeks already
      "position": "GK" | "DEF" | "MID" | "FWD" | "UNK",
      "evidence": "<one sentence copied VERBATIM from the article that supports this>",
      "confidence": <0..1>
    }
  ],
  "team_events": [
    {
      "type": "manager_change" | "rotation_expected" | "unrest" | "financial" | "motivation" | "weather" | "other",
      "direction": "positive" | "negative" | "neutral",   // for THIS team's performance in THIS match
      "magnitude": "small" | "medium" | "large",
      "evidence": "<one sentence copied VERBATIM from the article>",
      "confidence": <0..1>
    }
  ],
  "source_reliability": "official" | "reputable" | "tabloid" | "fan" | "unknown",
  "is_rumor": true | false
}

Rules:
- Output plain JSON only: no comments, no markdown, no trailing commas.
- Only include players of the requested team. Ignore the opponent unless asked.
- "evidence" MUST be an exact quote from the article text; if you cannot quote it, leave the item out.
- Manager press-conference quotes and official club statements are "official".
- Transfer gossip, contract talk and match reports of past games are NOT availability information.
- If nothing relevant, return {"team": ..., "relevant": false, "player_updates": [], "team_events": []}.
"""

USER_TEMPLATE = """Team: {team}
Opponent: {opponent}
Kick-off (UTC): {kickoff}
Known squad (name | position): {roster}

Article source: {source}
Published (UTC): {published}
Title: {title}
Text:
\"\"\"
{body}
\"\"\"
"""


def build_user_prompt(team: str, opponent: str, kickoff: str, roster: list[tuple[str, str]], source: str,
                      published: str, title: str, body: str, max_chars: int = 6000) -> str:
    roster_txt = "; ".join(f"{n} | {p}" for n, p in roster[:45]) if roster else "(not available)"
    body = (body or "").strip()
    if len(body) > max_chars:
        body = body[:max_chars] + " …"
    return USER_TEMPLATE.format(team=team, opponent=opponent, kickoff=kickoff, roster=roster_txt,
                                source=source, published=published, title=title, body=body)
