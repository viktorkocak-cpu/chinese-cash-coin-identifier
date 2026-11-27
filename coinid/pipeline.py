"""End-to-end identification: read -> retrieve -> (optional) visual re-rank."""
from __future__ import annotations

from dataclasses import dataclass

from .catalog import Catalog
from .reader import CoinReading, VisionModel, load_image_bytes, read_coin
from .retrieve import Candidate, find_candidates, missing_information, tied_at_top


@dataclass
class Identification:
    reading: CoinReading
    candidates: list[Candidate]
    ask_for: list[str]
    reranked: bool
    tied: int = 0   # catalogue entries that share the top score before re-rank

    def top(self, k: int = 3) -> list[Candidate]:
        return self.candidates[:k]


def _describe(e) -> str:
    parts = [e.inscription_pinyin, e.script and f"{e.script} script", e.metal,
             e.diameter_mm and f"{e.diameter_mm:g} mm", e.reverse and f"reverse: {e.reverse}", e.description]
    return "; ".join(p for p in parts if p)


def rerank_candidates(model: VisionModel, catalog: Catalog, cands: list[Candidate], query_images: list[bytes],
                      pool: int = 5, margin: float = 2.0, shortlist_max: int = 60) -> tuple[list[Candidate], bool]:
    """Re-rank candidates that tie on the text evidence.

    Many ties (e.g. 50 varieties of one Qing inscription from one mint): first a text-only shortlist,
    where the model matches the photo against the catalogue descriptions; then a visual comparison of
    the best `pool` candidates with their reference images."""
    if len(cands) < 2:
        return cands, False
    best = cands[0].score
    tied = [c for c in cands if best - c.score <= margin]
    if len(tied) > pool:
        listing = [(c.entry.id, [], _describe(c.entry)) for c in tied[:shortlist_max]]
        order = model.choose(query_images, listing)
        pos = {cid: i for i, cid in enumerate(order)}
        tied.sort(key=lambda c: pos.get(c.entry.id, 999))
        cands = tied + [c for c in cands if c not in tied]
    close = [c for c in cands[:pool] if c in tied and c.entry.images]
    if len(close) < 2:
        return cands, len(tied) > pool
    refs = [(c.entry.id, [load_image_bytes(p) for p in catalog.image_paths(c.entry)[:2]], _describe(c.entry))
            for c in close]
    order = model.choose(query_images, refs)
    pos = {cid: i for i, cid in enumerate(order)}
    close.sort(key=lambda c: pos.get(c.entry.id, 99))
    return close + [c for c in cands if c not in close], True


def identify(model: VisionModel, catalog: Catalog, obverse, reverse=None, diameter_mm: float | None = None,
             top_k: int = 3, rerank: bool = True, rerank_pool: int = 5) -> Identification:
    reading = read_coin(model, obverse, reverse)
    cands = find_candidates(catalog, reading, diameter_mm, top_k=500)
    tied = tied_at_top(cands)
    asks = missing_information(cands, reading, diameter_mm, reverse is not None)
    cands = cands[:max(top_k, rerank_pool, 60)]
    reranked = False
    if rerank:
        query = [load_image_bytes(obverse)] + ([load_image_bytes(reverse)] if reverse is not None else [])
        cands, reranked = rerank_candidates(model, catalog, cands, query, pool=rerank_pool)
    return Identification(reading, cands[:top_k], asks, reranked, tied)
