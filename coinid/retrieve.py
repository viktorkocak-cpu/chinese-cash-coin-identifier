"""Step 2: find candidates in the catalogue.

Retrieval is keyed on the inscription that step 1 read, not on image embeddings:
for cash coins the four characters decide the type, and catalogue images (rubbings,
studio photos) look very different from a user's phone photo. Diameter, script,
metal and reverse marks then separate the varieties that share an inscription.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import Catalog, CatalogEntry
from .reader import CoinReading

REVERSE_MARKS = ("crescent", "dot", "plain", "character", "star", "cloud")


@dataclass
class Candidate:
    entry: CatalogEntry
    score: float
    reasons: list[str] = field(default_factory=list)


def score_entry(entry: CatalogEntry, reading: CoinReading, diameter_mm: float | None) -> Candidate:
    s, why = 0.0, []
    if reading.reign_pinyin and entry.reign_pinyin:
        if entry.reign_pinyin.lower() == reading.reign_pinyin.lower():
            s += 10; why.append(f"era {entry.reign_pinyin}")
        else:
            s -= 10
    if reading.suffix and entry.suffix:
        if reading.suffix == entry.suffix:
            s += 3; why.append(entry.suffix)
        else:
            s -= 4
    if reading.script and entry.script:
        if reading.script == entry.script:
            s += 2; why.append(f"{entry.script} script")
        else:
            s -= 1.5  # scripts are sometimes confused (regular vs running), keep it soft
    if reading.metal and entry.metal and reading.metal != entry.metal:
        s -= 2
    if diameter_mm and entry.diameter_mm:
        diff = abs(diameter_mm - entry.diameter_mm)
        s += max(-4.0, 2.0 - diff)  # +2 at exact match, 0 at 2 mm, -4 floor
        if diff <= 1.0:
            why.append(f"{entry.diameter_mm:g} mm")
    if reading.reverse and entry.reverse:
        q = {m for m in REVERSE_MARKS if m in reading.reverse.lower()}
        c = {m for m in REVERSE_MARKS if m in entry.reverse.lower()}
        if q and c:
            if q == c:
                s += 1.5; why.append(f"reverse {entry.reverse}")
            elif not q & c:
                s -= 1.5
    return Candidate(entry, s, why)


def find_candidates(catalog: Catalog, reading: CoinReading, diameter_mm: float | None = None,
                    top_k: int = 10) -> list[Candidate]:
    pool = catalog.by_reign(reading.reign_pinyin) if reading.reign_pinyin else []
    if not pool:  # era not read or not in catalogue: score everything, the score will be low
        pool = catalog.entries
    ranked = sorted((score_entry(e, reading, diameter_mm) for e in pool), key=lambda c: -c.score)
    return ranked[:top_k]


def missing_information(cands: list[Candidate], reading: CoinReading, diameter_mm: float | None,
                        has_reverse: bool) -> list[str]:
    """What the user should add to separate the remaining top candidates."""
    top = [c.entry for c in cands[:5]]
    asks = []
    diam = {e.diameter_mm for e in top if e.diameter_mm}
    if diameter_mm is None and len(diam) > 1 and max(diam) - min(diam) >= 1.5:
        asks.append("diameter")
    rev = {(e.reverse or "").lower() for e in top if e.reverse}
    if not has_reverse and len(rev) > 1:
        asks.append("reverse_photo")
    if reading.confidence < 0.5 or not reading.reign_pinyin:
        asks.append("clearer_obverse_photo")
    return asks
