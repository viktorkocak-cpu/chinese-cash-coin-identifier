"""Build data/public/catalog.json from manifest.json + readings.json.

Usage:
    python scripts/build_catalog.py --data data/public
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coinid.public_data import build_catalog  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public")
    args = ap.parse_args()
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    rp = data / "readings.json"
    readings = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    cat = build_catalog(manifest, readings)
    cat.save(data / "catalog.json")
    print(f"{len(cat)} catalogue types from {len(manifest)} photos "
          f"({sum(1 for e in cat.entries if e.reign_pinyin)} with era, "
          f"{sum(1 for e in cat.entries if e.script)} with script)")


if __name__ == "__main__":
    main()
