"""球队中文名：只用于显示（scan 打印推荐时），账本、信号日志、新闻日志里仍是原来的英文规范名（football-data 写法）。

键是历史数据里的规范名（data/raw 里 football-data.co.uk 的写法，scan / 账本用的就是它）；没有收录的队名原样显示。
"""
from __future__ import annotations

import re

TEAMS_CN = {
    # 意甲 / 近几季在意甲的
    "Atalanta": "亚特兰大", "Bologna": "博洛尼亚", "Cagliari": "卡利亚里", "Como": "科莫", "Cremonese": "克雷莫纳",
    "Empoli": "恩波利", "Fiorentina": "佛罗伦萨", "Frosinone": "弗罗西诺内", "Genoa": "热那亚", "Inter": "国际米兰",
    "Juventus": "尤文图斯", "Lazio": "拉齐奥", "Lecce": "莱切", "Milan": "AC米兰", "Monza": "蒙扎", "Napoli": "那不勒斯",
    "Parma": "帕尔马", "Pisa": "比萨", "Roma": "罗马", "Salernitana": "萨勒尼塔纳", "Sassuolo": "萨索洛",
    "Torino": "都灵", "Udinese": "乌迪内斯", "Venezia": "威尼斯", "Verona": "维罗纳",
    # 意乙
    "Arezzo": "阿雷佐", "Ascoli": "阿斯科利", "Avellino": "阿韦利诺", "Bari": "巴里", "Benevento": "贝内文托",
    "Brescia": "布雷西亚", "Carrarese": "卡拉雷塞", "Catanzaro": "卡坦扎罗", "Cesena": "切塞纳", "Cittadella": "奇塔代拉",
    "Cosenza": "科森扎", "Juve Stabia": "斯塔比亚", "Mantova": "曼托瓦", "Modena": "摩德纳", "Padova": "帕多瓦",
    "Palermo": "巴勒莫", "Pescara": "佩斯卡拉", "Reggiana": "雷吉亚纳", "Sampdoria": "桑普多利亚", "Spezia": "斯佩齐亚",
    "Sudtirol": "南蒂罗尔", "Vicenza": "维琴察", "Virtus Entella": "恩泰拉",
}


def cn(name) -> str:
    """规范名 → 中文名；没有收录的原样返回。"""
    return TEAMS_CN.get(str(name), str(name))


def cn_label(label: str, home: str, away: str) -> str:
    """盘口名称里的队名换成中文：'Como 胜' → '科莫 胜'，'让球 Como -1.5' → '让球 科莫 -1.5'，'Como进球 大1.5' → '科莫进球 大1.5'。
    先换长的名字，避免一个队名是另一个的一部分（如 Juve Stabia / Juventus 不会互相影响）。"""
    out = str(label)
    for n in sorted({str(home), str(away)}, key=len, reverse=True):
        if n and n in TEAMS_CN:
            out = re.sub(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", TEAMS_CN[n], out)
    return out


__all__ = ["TEAMS_CN", "cn", "cn_label"]
