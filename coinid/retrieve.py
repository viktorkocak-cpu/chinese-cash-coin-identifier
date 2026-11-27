"""Step 2: find candidates in the catalogue.

Retrieval is keyed on the inscription (as pinyin) that step 1 read, not on image embeddings:
for cash coins the four characters decide the type, and catalogue images (rubbings,
studio photos) look very different from a user's phone photo. Diameter, script,
metal and reverse marks then separate the varieties that share an inscription.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .catalog import Catalog, CatalogEntry
from .reader import CoinReading

REVERSE_MARKS = ("crescent", "dot", "plain", "character", "star", "cloud")


@dataclass
class Candidate:
    entry: CatalogEntry
    score: float
    reasons: list[str] = field(default_factory=list)


def syllables(text: str | None) -> list[str]:
    return re.findall(r"[a-zü]+", (text or "").lower())


def inscription_similarity(a: str | None, b: str | None) -> float:
    """Longest common subsequence of pinyin syllables / length of the longer inscription (0..1).
    Tolerates one misread or OCR-damaged syllable: 'Yuan Feng tong bao' vs 'Yuan Feng yuan bao' = 0.75."""
    x, y = syllables(a), syllables(b)
    if not x or not y:
        return 0.0
    dp = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    for i, xi in enumerate(x):
        for j, yj in enumerate(y):
            dp[i + 1][j + 1] = dp[i][j] + 1 if xi == yj else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1] / max(len(x), len(y))


def score_entry(entry: CatalogEntry, reading: CoinReading, diameter_mm: float | None) -> Candidate:
    s, why = 0.0, []
    sim = inscription_similarity(reading.query_pinyin, entry.inscription_pinyin)
    if reading.query_pinyin and entry.inscription_pinyin:
        s += 14 * sim - 8   # exact: +6, one syllable off (of 4): +2.5, half: -1
        if sim == 1:
            why.append(entry.inscription_pinyin)
        elif sim >= 0.5:
            why.append(f"inscription ~{entry.inscription_pinyin}")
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
        # mint marks and reverse characters: word overlap ("Boo chiowan" vs "Boo chiowan left and right")
        qw = _words(reading.reverse) - STOP
        cw = _words(entry.reverse) - STOP
        if qw and cw:
            ov = len(qw & cw) / len(qw)
            if ov > 0:
                s += 3 * ov
                if ov >= 0.5:
                    why.append(f"reverse ~{entry.reverse[:40]}")
    return Candidate(entry, s, why)


STOP = {"left", "right", "above", "below", "and", "the", "rev", "top", "bottom", "with", "plain", "dot", "crescent"}


def _words(t: str | None) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", (t or "").lower()))


def find_candidates(catalog: Catalog, reading: CoinReading, diameter_mm: float | None = None,
                    top_k: int = 10, min_similarity: float = 0.7) -> list[Candidate]:
    q = reading.query_pinyin
    pool = [e for e in catalog.entries if inscription_similarity(q, e.inscription_pinyin) >= min_similarity] if q else []
    if not pool:  # nothing close: score everything, the scores will be low and the UI says so
        pool = catalog.entries
    ranked = sorted((score_entry(e, reading, diameter_mm) for e in pool), key=lambda c: -c.score)
    return ranked[:top_k]


def tied_at_top(cands: list[Candidate], margin: float = 0.01) -> int:
    return sum(1 for c in cands if cands and cands[0].score - c.score <= margin)


def missing_information(cands: list[Candidate], reading: CoinReading, diameter_mm: float | None,
                        has_reverse: bool) -> list[str]:
    """What the user should add to separate the remaining top candidates."""
    top = [c.entry for c in cands[:5]]
    asks = []
    if tied_at_top(cands) > 5:
        asks.append("too_many_ties")
    diam = {e.diameter_mm for e in top if e.diameter_mm}
    if diameter_mm is None and len(diam) > 1 and max(diam) - min(diam) >= 1.5:
        asks.append("diameter")
    rev = {(e.reverse or "").lower() for e in top if e.reverse}
    if not has_reverse and len(rev) > 1:
        asks.append("reverse_photo")
    if reading.confidence < 0.5 or not reading.query_pinyin:
        asks.append("clearer_obverse_photo")
    return asks
