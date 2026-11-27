"""Northern Song (960-1127) reign titles used on cash coins.

These are historical facts (era names, emperors, years), compiled for this project.
They are not taken from any copyrighted catalogue.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ReignTitle:
    pinyin: str          # e.g. "Yuan Feng"
    hanzi: str           # e.g. "元豐"
    emperor: str         # temple name, e.g. "Shenzong"
    start: int           # first year of the era
    end: int             # last year of the era
    suffixes: tuple      # inscription endings seen with this era: tong bao / yuan bao / zhong bao


NORTHERN_SONG = [
    ReignTitle("Song Yuan", "宋元", "Taizu", 960, 976, ("tong bao",)),
    ReignTitle("Tai Ping", "太平", "Taizong", 976, 984, ("tong bao",)),
    ReignTitle("Chun Hua", "淳化", "Taizong", 990, 994, ("yuan bao",)),
    ReignTitle("Zhi Dao", "至道", "Taizong", 995, 997, ("yuan bao",)),
    ReignTitle("Xian Ping", "咸平", "Zhenzong", 998, 1003, ("yuan bao",)),
    ReignTitle("Jing De", "景德", "Zhenzong", 1004, 1007, ("yuan bao",)),
    ReignTitle("Xiang Fu", "祥符", "Zhenzong", 1008, 1016, ("yuan bao", "tong bao")),
    ReignTitle("Tian Xi", "天禧", "Zhenzong", 1017, 1021, ("tong bao",)),
    ReignTitle("Tian Sheng", "天聖", "Renzong", 1023, 1032, ("yuan bao",)),
    ReignTitle("Ming Dao", "明道", "Renzong", 1032, 1033, ("yuan bao",)),
    ReignTitle("Jing You", "景祐", "Renzong", 1034, 1038, ("yuan bao",)),
    ReignTitle("Huang Song", "皇宋", "Renzong", 1038, 1040, ("tong bao",)),
    ReignTitle("Kang Ding", "康定", "Renzong", 1040, 1040, ("yuan bao",)),
    ReignTitle("Qing Li", "慶曆", "Renzong", 1041, 1048, ("zhong bao",)),
    ReignTitle("Zhi He", "至和", "Renzong", 1054, 1056, ("yuan bao", "tong bao", "zhong bao")),
    ReignTitle("Jia You", "嘉祐", "Renzong", 1056, 1063, ("yuan bao", "tong bao")),
    ReignTitle("Zhi Ping", "治平", "Yingzong", 1064, 1067, ("yuan bao", "tong bao")),
    ReignTitle("Xi Ning", "熙寧", "Shenzong", 1068, 1077, ("yuan bao", "tong bao", "zhong bao")),
    ReignTitle("Yuan Feng", "元豐", "Shenzong", 1078, 1085, ("tong bao",)),
    ReignTitle("Yuan You", "元祐", "Zhezong", 1086, 1094, ("tong bao",)),
    ReignTitle("Shao Sheng", "紹聖", "Zhezong", 1094, 1098, ("yuan bao", "tong bao", "zhong bao")),
    ReignTitle("Yuan Fu", "元符", "Zhezong", 1098, 1100, ("tong bao", "zhong bao")),
    ReignTitle("Jian Guo", "建國", "Huizong", 1101, 1101, ("tong bao",)),
    ReignTitle("Sheng Song", "聖宋", "Huizong", 1101, 1101, ("yuan bao", "tong bao")),
    ReignTitle("Chong Ning", "崇寧", "Huizong", 1102, 1106, ("tong bao", "zhong bao")),
    ReignTitle("Da Guan", "大觀", "Huizong", 1107, 1110, ("tong bao",)),
    ReignTitle("Zheng He", "政和", "Huizong", 1111, 1118, ("tong bao", "zhong bao")),
    ReignTitle("Chong He", "重和", "Huizong", 1118, 1119, ("tong bao",)),
    ReignTitle("Xuan He", "宣和", "Huizong", 1119, 1125, ("yuan bao", "tong bao")),
    ReignTitle("Jing Kang", "靖康", "Qinzong", 1126, 1127, ("yuan bao", "tong bao")),
]

SUFFIX_HANZI = {"tong bao": "通寶", "yuan bao": "元寶", "zhong bao": "重寶"}

BY_PINYIN = {r.pinyin.lower(): r for r in NORTHERN_SONG}
BY_HANZI = {r.hanzi: r for r in NORTHERN_SONG}

# Common simplified/variant forms a reader may return.
HANZI_VARIANTS = {"丰": "豐", "宝": "寶", "圣": "聖", "历": "曆", "庆": "慶", "观": "觀",
                  "宁": "寧", "绍": "紹", "国": "國", "钱": "錢", "重": "重", "祐": "祐", "佑": "祐"}


def eras_overlapping(start: int, end: int, emperor: str | None = None) -> list[ReignTitle]:
    """Reign titles whose years overlap [start, end] (optionally restricted to one emperor)."""
    out = [r for r in NORTHERN_SONG if r.start <= end and r.end >= start]
    if emperor:
        out = [r for r in out if r.emperor.lower() == emperor.lower()]
    return out
