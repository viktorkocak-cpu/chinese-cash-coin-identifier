"""Turn the public manifest (+ cached model readings) into a catalogue."""
from __future__ import annotations

from collections import Counter, defaultdict

from .catalog import Catalog, CatalogEntry
from .reader import CoinReading
from .reign_titles import NORTHERN_SONG, ReignTitle


def era_for_years(start: int, end: int, emperor: str | None = None) -> ReignTitle | None:
    """Era with the largest overlap with [start, end]; None if there is no clear winner."""
    scored = []
    for r in NORTHERN_SONG:
        if emperor and r.emperor.lower() != emperor.lower():
            continue
        overlap = min(end, r.end) - max(start, r.start)
        if overlap >= 0:
            scored.append((overlap, r))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def true_era(rec: dict) -> ReignTitle | None:
    """Ground-truth era from the file name, only when the casting years pin it down."""
    if rec.get("cast_years"):
        return era_for_years(*rec["cast_years"], emperor=rec["emperor"])
    eras = [r for r in NORTHERN_SONG if r.emperor.lower() == rec["emperor"].lower()]
    return eras[0] if len(eras) == 1 else None


def _majority(values):
    values = [v for v in values if v]
    if not values:
        return None
    (val, n), = Counter(values).most_common(1)
    return val if n > len(values) / 2 else None


def build_catalog(manifest: list[dict], readings: dict[str, dict], exclude: set[str] = frozenset()) -> Catalog:
    """One entry per Schjöth number. Era comes from the file name when unambiguous, otherwise from
    the model readings of the reference photos; script / suffix / metal always come from readings."""
    groups = defaultdict(list)
    for rec in manifest:
        if rec["image"] not in exclude:
            groups[rec["schjoth"]].append(rec)
    entries = []
    for s, recs in groups.items():
        reads = [CoinReading.from_model(readings[r["image"]]) for r in recs if r["image"] in readings]
        era = true_era(recs[0])
        reign = era.pinyin if era else _majority([x.reign_pinyin for x in reads])
        diam = [r["diameter_mm"] for r in recs if r.get("diameter_mm")]
        entries.append(CatalogEntry(
            id=f"S-{s}",
            reign_pinyin=reign,
            suffix=_majority([x.suffix for x in reads]),
            emperor=recs[0]["emperor"],
            years=tuple(recs[0]["cast_years"] or recs[0]["reign_years"]),
            script=_majority([x.script for x in reads]),
            metal=_majority([x.metal for x in reads]),
            diameter_mm=round(sum(diam) / len(diam), 1) if diam else None,
            reverse=_majority([x.reverse for x in reads]),
            refs={"schjoth": s},
            images=[r["image"] for r in recs],
            source={"author": recs[0].get("author") or "Gary Lee Todd",
                    "license": recs[0].get("license", "CC0"),
                    "url": recs[0].get("page_url")},
        ))
    entries.sort(key=lambda e: (e.years or (0, 0))[0])
    return Catalog(entries)
