"""Read every reference photo once with the vision model and cache the raw result.

The cache (readings.json) is reused by build_catalog.py and by the evaluation, so the
expensive step runs once per photo.

Usage:
    ANTHROPIC_API_KEY=... python scripts/annotate.py --data data/public
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coinid.reader import ClaudeVision, load_image_bytes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    cache_path = data / "readings.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    model = ClaudeVision(model=args.model) if args.model else ClaudeVision()
    todo = [r for r in manifest if r["image"] not in cache]
    print(f"{len(todo)} photos to read ({len(cache)} cached)")
    for i, rec in enumerate(todo, 1):
        try:
            cache[rec["image"]] = model.read([load_image_bytes(data / rec["image"])])
        except Exception as e:  # keep going, report at the end
            print("  failed:", rec["image"], e)
            continue
        if i % 10 == 0:
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {i}/{len(todo)}")
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print("usage:", model.usage)


if __name__ == "__main__":
    main()
