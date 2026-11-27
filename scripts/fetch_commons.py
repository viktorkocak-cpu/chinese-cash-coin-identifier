"""Download the public reference set: CC0 photos of Northern Song cash coins
from the Gary Lee Todd collection on Wikimedia Commons.

File names in that collection encode the Schjöth catalogue number, the emperor,
the casting years and the diameter, e.g.
    "186 S-547 Shenzong, 1067-1085, 1078-1085, 25.5mm.jpg"
which gives us labelled data without copying any catalogue.

Usage:
    python scripts/fetch_commons.py --out data/public
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests

API = "https://commons.wikimedia.org/w/api.php"
CATEGORY = "Category:Coins of China in collection of Prof. Gary Lee Todd"
UA = "coinid/0.1 (portfolio project; https://github.com/) python-requests"
NORTHERN_SONG_EMPERORS = {"taizu", "taizong", "zhenzong", "renzong", "yingzong",
                          "shenzong", "zhezong", "huizong", "qinzong"}
ALLOWED_LICENSES = {"CC0", "Public domain"}

NAME_RE = re.compile(
    r"^(?P<seq>\d{3})\s+S-(?P<s>\d+[a-z]?)\s+(?P<emperor>[A-Za-z]+)"
    r"(?:\s*\([^)]*\))?,\s*(?P<r1>\d{3,4})-(?P<r2>\d{3,4})"
    r"(?:,\s*(?P<c1>\d{3,4})-(?P<c2>\d{3,4}))?(?:\s*ff)?"
    r"(?:,\s*(?P<d>\d+(?:\.\d+)?)(?:\s*&\s*\d+(?:\.\d+)?)?\s*mm)?"
    r"(?:,\s*(?P<extra>[^.]*))?\.(?:jpe?g|png)$", re.I)


def parse_name(title: str) -> dict | None:
    name = title.split(":", 1)[-1]
    m = NAME_RE.match(name)
    if not m:
        return None
    g = m.groupdict()
    return {
        "file": name,
        "seq": int(g["seq"]),
        "schjoth": g["s"],
        "emperor": g["emperor"].capitalize(),
        "reign_years": [int(g["r1"]), int(g["r2"])],
        "cast_years": [int(g["c1"]), int(g["c2"])] if g["c1"] else None,
        "diameter_mm": float(g["d"]) if g["d"] else None,
        "extra": (g["extra"] or "").strip() or None,
    }


def api(session: requests.Session, **params) -> dict:
    params |= {"format": "json", "formatversion": "2"}
    for attempt in range(5):
        r = session.get(API, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Commons API rate limit")


def list_files(session) -> list[str]:
    titles, cont = [], {}
    while True:
        data = api(session, action="query", list="categorymembers", cmtitle=CATEGORY,
                   cmtype="file", cmlimit="500", **cont)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        cont = data["continue"]


def file_info(session, titles: list[str], width: int) -> dict:
    out = {}
    for i in range(0, len(titles), 40):
        data = api(session, action="query", prop="imageinfo", titles="|".join(titles[i:i + 40]),
                   iiprop="url|extmetadata|size", iiurlwidth=str(width))
        for p in data["query"]["pages"]:
            if "imageinfo" not in p:
                continue
            ii = p["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            out[p["title"]] = {
                "thumb_url": ii.get("thumburl") or ii["url"],
                "page_url": ii.get("descriptionurl"),
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "author": re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip(),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/public")
    ap.add_argument("--width", type=int, default=1024)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    s = requests.Session()
    s.headers["User-Agent"] = UA
    titles = list_files(s)
    parsed = {t: parse_name(t) for t in titles}
    keep = [t for t, p in parsed.items() if p and p["emperor"].lower() in NORTHERN_SONG_EMPERORS]
    print(f"{len(titles)} files in category, {len(keep)} Northern Song files with parseable names")

    info = file_info(s, keep, args.width)
    manifest = []
    for t in keep:
        meta = info.get(t)
        if not meta or not any(l.lower() in meta["license"].lower() for l in ALLOWED_LICENSES):
            print("skip (license):", t, meta and meta["license"])
            continue
        rec = parsed[t] | {"image": f"images/{parsed[t]['seq']:03d}_S{parsed[t]['schjoth']}.jpg"} | meta
        dest = out / rec["image"]
        if not dest.exists():
            r = s.get(meta["thumb_url"], timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            time.sleep(0.3)
        manifest.append(rec)
    manifest.sort(key=lambda r: r["seq"])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(manifest)} images + manifest.json to {out}")


if __name__ == "__main__":
    main()
