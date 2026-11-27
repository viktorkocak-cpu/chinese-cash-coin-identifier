"""Step 1: read the coin.

The vision model only does perception: which character sits at which position, what the
script looks like, what is on the reverse. Everything that can be decided by rules
(reading order, which era the characters belong to) is done in code, so it is testable
and does not depend on the model "knowing" numismatics.
"""
from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from PIL import Image

from .catalog import SCRIPTS
from .reign_titles import BY_HANZI, HANZI_VARIANTS, SUFFIX_HANZI

DEFAULT_MODEL = os.environ.get("COINID_MODEL", "claude-sonnet-5-5")

READ_TOOL = {
    "name": "report_coin_reading",
    "description": "Report what is visible on a Chinese cast cash coin.",
    "input_schema": {
        "type": "object",
        "properties": {
            "is_cash_coin": {"type": "boolean", "description": "Round coin with a square hole and characters."},
            "top": {"type": "string", "description": "Single traditional Chinese character above the hole, '' if illegible."},
            "right": {"type": "string", "description": "Character to the right of the hole (viewer's right)."},
            "bottom": {"type": "string", "description": "Character below the hole."},
            "left": {"type": "string", "description": "Character to the left of the hole."},
            "pinyin": {"type": "string",
                       "description": "Pinyin of the obverse inscription in its normal reading order, syllables separated "
                                      "by spaces, e.g. 'Kai Yuan tong bao' or 'Ban Liang'. '' if unsure."},
            "script": {"type": "string", "enum": list(SCRIPTS) + ["unknown"],
                       "description": "Calligraphic style of the obverse inscription."},
            "metal": {"type": "string", "enum": ["bronze", "iron", "unknown"]},
            "reverse": {"type": "string",
                        "description": "Reverse description if a reverse photo is given: 'plain', or marks such as "
                                       "'crescent above', 'dot below', or characters with position. Manchu mint marks: give "
                                       "the standard transliteration, e.g. 'Boo chiowan left and right'. 'unknown' if no reverse."},
            "confidence": {"type": "number", "description": "0-1, confidence that all four characters are read correctly."},
            "notes": {"type": "string", "description": "Anything unusual: damage, possible fake, unclear characters."},
        },
        "required": ["is_cash_coin", "top", "right", "bottom", "left", "script", "metal", "reverse", "confidence"],
    },
}

READ_PROMPT = (
    "You are looking at photos of a Chinese cast cash coin. The first image is the obverse; a second image, "
    "if present, is the reverse. If one image shows both sides, the side with four characters around the hole "
    "is the obverse. Report each obverse character by its position around the square hole, "
    "exactly as you see it (do not guess the inscription from context). Use traditional characters. "
    "Identify the script style. Call the report_coin_reading tool."
)


class VisionModel(Protocol):
    def read(self, images: list[bytes]) -> dict: ...
    def choose(self, query_images: list[bytes], candidates: list[tuple[str, list[bytes], str]]) -> list[str]: ...


@dataclass
class CoinReading:
    chars: dict                      # {"top": "元", "right": "豐", "bottom": "通", "left": "寶"}
    script: str | None
    metal: str | None
    reverse: str | None
    confidence: float
    is_cash_coin: bool = True
    notes: str = ""
    model_pinyin: str | None = None
    # derived
    reign_pinyin: str | None = None
    suffix: str | None = None
    reading_order: str | None = None  # "clockwise" | "top-bottom-right-left"
    inscription: str | None = None
    alternatives: list = field(default_factory=list)

    @classmethod
    def from_model(cls, raw: dict) -> "CoinReading":
        chars = {k: normalize_char(raw.get(k, "")) for k in ("top", "right", "bottom", "left")}
        script = str(raw.get("script") or "").strip().lower().replace(" ", "_")
        script = {"official": "li", "clerical": "li", "standard": "regular", "cursive": "grass"}.get(script, script)
        metal = str(raw.get("metal") or "").strip().lower()
        r = cls(chars=chars,
                script=script if script in SCRIPTS else None,
                metal=metal if metal in ("bronze", "iron", "lead") else None,
                reverse=None if raw.get("reverse") in (None, "", "unknown") else raw["reverse"],
                confidence=_float(raw.get("confidence")),
                is_cash_coin=bool(raw.get("is_cash_coin", True)),
                notes=raw.get("notes", "") or "",
                model_pinyin=(raw.get("pinyin") or "").strip() or None)
        r.resolve()
        return r

    @property
    def query_pinyin(self) -> str | None:
        """Inscription used for retrieval: rule-based Northern Song reading if available, else the model's pinyin."""
        if self.reign_pinyin and self.suffix:
            return f"{self.reign_pinyin} {self.suffix}"
        return self.model_pinyin or self.reign_pinyin

    def resolve(self) -> None:
        """Try both reading orders and keep the one that forms a known era name."""
        c = self.chars
        orders = {
            "top-bottom-right-left": c["top"] + c["bottom"] + c["right"] + c["left"],
            "clockwise": c["top"] + c["right"] + c["bottom"] + c["left"],
        }
        hits = []
        for order, text in orders.items():
            era = BY_HANZI.get(text[:2])
            if era:
                suffix = next((p for p, h in SUFFIX_HANZI.items() if h == text[2:4]), None)
                hits.append((order, text, era, suffix))
        # prefer a full match (era + valid suffix for that era)
        hits.sort(key=lambda h: (h[3] is None, h[3] not in h[2].suffixes if h[3] else True))
        if hits:
            order, text, era, suffix = hits[0]
            self.reading_order, self.inscription = order, text
            self.reign_pinyin, self.suffix = era.pinyin, suffix
            self.alternatives = [h[2].pinyin for h in hits[1:]]
        else:
            # partial: any two adjacent characters that form an era name
            for a, b in (("top", "bottom"), ("top", "right"), ("right", "left"), ("bottom", "left")):
                era = BY_HANZI.get(c[a] + c[b])
                if era:
                    self.reign_pinyin = era.pinyin
                    break


def _float(x) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return 0.0


def normalize_char(ch: str) -> str:
    ch = str(ch or "").strip()[:1]
    return HANZI_VARIANTS.get(ch, ch)


def load_image_bytes(src, max_side: int = 1024) -> bytes:
    """Accept a path, bytes or PIL image; return a JPEG no larger than max_side."""
    if isinstance(src, (str, Path)):
        im = Image.open(src)
    elif isinstance(src, bytes):
        im = Image.open(io.BytesIO(src))
    else:
        im = src
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def _img_block(b: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(b).decode()}}


class ClaudeVision:
    """VisionModel backed by the Anthropic API."""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def _track(self, resp) -> None:
        self.usage["calls"] += 1
        self.usage["input_tokens"] += resp.usage.input_tokens
        self.usage["output_tokens"] += resp.usage.output_tokens

    def read(self, images: list[bytes]) -> dict:
        content = [_img_block(b) for b in images] + [{"type": "text", "text": READ_PROMPT}]
        resp = self.client.messages.create(
            model=self.model, max_tokens=800, tools=[READ_TOOL],
            tool_choice={"type": "tool", "name": "report_coin_reading"},
            messages=[{"role": "user", "content": content}])
        self._track(resp)
        return next(b.input for b in resp.content if b.type == "tool_use")

    def choose(self, query_images: list[bytes], candidates: list[tuple[str, list[bytes], str]]) -> list[str]:
        """Visual re-rank: show the query and candidate reference images, get an ordering of candidate ids."""
        ids = [cid for cid, _, _ in candidates]
        content = [{"type": "text", "text": "QUERY COIN (obverse, then reverse if present):"}]
        content += [_img_block(b) for b in query_images]
        for cid, imgs, text in candidates:
            content.append({"type": "text", "text": f"CANDIDATE {cid}: {text}".strip()})
            content += [_img_block(b) for b in imgs[:2]]
        if not any(imgs for _, imgs, _ in candidates):
            content.append({"type": "text", "text": "(No reference images in this round: judge from the descriptions.)"})
        content.append({"type": "text", "text": (
            "Candidates share (nearly) the same inscription. Reference images may be photos or black-and-white ink "
            "rubbings, so ignore colour and patina. Use the candidate descriptions too. Compare calligraphy details (stroke shapes, character size "
            "and spacing, rim width, hole size, reverse marks) and rank the candidates from most to least similar "
            "to the query coin. Call the rank_candidates tool.")})
        tool = {"name": "rank_candidates", "description": "Rank candidate ids by visual similarity.",
                "input_schema": {"type": "object", "properties": {
                    "ranking": {"type": "array", "items": {"type": "string", "enum": ids}},
                    "reason": {"type": "string"}}, "required": ["ranking"]}}
        resp = self.client.messages.create(
            model=self.model, max_tokens=600, tools=[tool], tool_choice={"type": "tool", "name": "rank_candidates"},
            messages=[{"role": "user", "content": content}])
        self._track(resp)
        ranking = next(b.input for b in resp.content if b.type == "tool_use").get("ranking", [])
        return [i for i in ranking if i in ids] + [i for i in ids if i not in ranking]


def read_coin(model: VisionModel, obverse, reverse=None) -> CoinReading:
    images = [load_image_bytes(obverse)] + ([load_image_bytes(reverse)] if reverse is not None else [])
    return CoinReading.from_model(model.read(images))
