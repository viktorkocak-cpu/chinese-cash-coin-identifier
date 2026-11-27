"""Catalogue schema and loading.

A catalogue is a JSON list of entries. The public demo ships a catalogue built from
CC0 photographs; a private catalogue (e.g. one you build from a reference book you own)
uses the same schema and is loaded from a path you choose. Private catalogues are never
committed (see .gitignore).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

SCRIPTS = ("seal", "regular", "running", "grass", "li", "slender_gold")


@dataclass
class CatalogEntry:
    id: str                                  # e.g. "S-547" (Schjöth number) or a private-catalogue number
    reign_pinyin: str | None = None          # "Yuan Feng"
    suffix: str | None = None                # "tong bao" | "yuan bao" | "zhong bao"
    emperor: str | None = None
    years: tuple[int, int] | None = None
    script: str | None = None                # one of SCRIPTS
    metal: str | None = None                 # "bronze" | "iron"
    diameter_mm: float | None = None
    reverse: str | None = None               # free text, e.g. "plain", "crescent above"
    description: str | None = None
    refs: dict = field(default_factory=dict)  # {"schjoth": "547", ...}
    images: list[str] = field(default_factory=list)   # reference images, relative to the catalogue file
    source: dict = field(default_factory=dict)        # {"author": ..., "license": ..., "url": ...}

    @property
    def inscription_pinyin(self) -> str | None:
        if self.reign_pinyin and self.suffix:
            return f"{self.reign_pinyin} {self.suffix}"
        return self.reign_pinyin

    @classmethod
    def from_dict(cls, d: dict) -> "CatalogEntry":
        d = dict(d)
        if d.get("years"):
            d["years"] = tuple(d["years"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.years:
            d["years"] = list(self.years)
        return d


class Catalog:
    def __init__(self, entries: list[CatalogEntry], root: Path | None = None):
        self.entries = entries
        self.root = root or Path(".")

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([CatalogEntry.from_dict(d) for d in data], root=path.parent)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([e.to_dict() for e in self.entries], ensure_ascii=False, indent=1),
                              encoding="utf-8")

    def image_paths(self, entry: CatalogEntry) -> list[Path]:
        return [self.root / p for p in entry.images]

    def by_reign(self, reign_pinyin: str) -> list[CatalogEntry]:
        key = reign_pinyin.lower()
        return [e for e in self.entries if (e.reign_pinyin or "").lower() == key]

    def __len__(self) -> int:
        return len(self.entries)
