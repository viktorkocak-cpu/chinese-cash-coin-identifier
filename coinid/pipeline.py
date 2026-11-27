"""End-to-end identification: read -> retrieve -> (optional) visual re-rank."""
from __future__ import annotations

from dataclasses import dataclass

from .catalog import Catalog
from .reader import CoinReading, VisionModel, load_image_bytes, read_coin
from .retrieve import Candidate, find_candidates, missing_information


@dataclass
class Identification:
    reading: CoinReading
    candidates: list[Candidate]
    ask_for: list[str]
    reranked: bool

    def top(self, k: int = 3) -> list[Candidate]:
        return self.candidates[:k]


def rerank_candidates(model: VisionModel, catalog: Catalog, cands: list[Candidate], query_images: list[bytes],
                      pool: int = 5, margin: float = 2.0) -> tuple[list[Candidate], bool]:
    """Visual re-rank, only among candidates that tie on the text evidence and have reference images."""
    if len(cands) < 2:
        return cands, False
    best = cands[0].score
    close = [c for c in cands[:pool] if best - c.score <= margin and c.entry.images]
    if len(close) < 2:
        return cands, False
    refs = [(c.entry.id, [load_image_bytes(p) for p in catalog.image_paths(c.entry)[:2]]) for c in close]
    order = model.choose(query_images, refs)
    pos = {cid: i for i, cid in enumerate(order)}
    close.sort(key=lambda c: pos.get(c.entry.id, 99))
    return close + [c for c in cands if c not in close], True


def identify(model: VisionModel, catalog: Catalog, obverse, reverse=None, diameter_mm: float | None = None,
             top_k: int = 3, rerank: bool = True, rerank_pool: int = 5) -> Identification:
    reading = read_coin(model, obverse, reverse)
    cands = find_candidates(catalog, reading, diameter_mm, top_k=max(top_k, rerank_pool))
    reranked = False
    if rerank:
        query = [load_image_bytes(obverse)] + ([load_image_bytes(reverse)] if reverse is not None else [])
        cands, reranked = rerank_candidates(model, catalog, cands, query, pool=rerank_pool)
    asks = missing_information(cands, reading, diameter_mm, reverse is not None)
    return Identification(reading, cands[:top_k], asks, reranked)
