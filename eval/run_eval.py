"""Leave-one-out evaluation on the public CC0 set.

For every photo: remove it from the catalogue, use its cached reading as the query,
and check whether the right Schjöth type comes back. Ground truth comes from the
file names, never from the model.

Reported:
  era accuracy   - did step 1 read the right era (only photos whose years pin the era down)
  top-1 / top-3  - right Schjöth type among the first 1 / 3 candidates
                   (only "answerable" photos: another photo of the same type stays in the catalogue)
Each metric is reported with and without the diameter, to show what the measurement adds.

Usage:
    python eval/run_eval.py --data data/public                # text evidence only, no API calls
    ANTHROPIC_API_KEY=... python eval/run_eval.py --rerank    # + visual re-rank (extra API calls)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coinid.pipeline import rerank_candidates  # noqa: E402
from coinid.public_data import build_catalog, true_era  # noqa: E402
from coinid.reader import CoinReading, load_image_bytes  # noqa: E402
from coinid.retrieve import find_candidates  # noqa: E402


def evaluate(manifest, readings, data_dir: Path, use_diameter: bool, model=None):
    rows = []
    for q in manifest:
        if q["image"] not in readings:
            continue
        catalog = build_catalog(manifest, readings, exclude={q["image"]})
        catalog.root = data_dir
        reading = CoinReading.from_model(readings[q["image"]])
        cands = find_candidates(catalog, reading, q["diameter_mm"] if use_diameter else None, top_k=5)
        if model is not None:
            cands, _ = rerank_candidates(model, catalog, cands, [load_image_bytes(data_dir / q["image"])])
        truth = f"S-{q['schjoth']}"
        ids = [c.entry.id for c in cands]
        era = true_era(q)
        rows.append({
            "image": q["image"], "truth": truth,
            "answerable": any(e.id == truth for e in catalog.entries),
            "era_truth": era.pinyin if era else "",
            "era_read": reading.reign_pinyin or "",
            "inscription_read": reading.inscription or "".join(reading.chars.values()),
            "script_read": reading.script or "",
            "confidence": reading.confidence,
            "top1": ids[:1] == [truth], "top3": truth in ids[:3],
            "predicted": " ".join(ids[:3]),
        })
    return rows


def summarize(rows):
    ans = [r for r in rows if r["answerable"]]
    era = [r for r in rows if r["era_truth"]]
    pct = lambda n, d: f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"
    return {
        "photos": len(rows),
        "era accuracy": pct(sum(r["era_read"] == r["era_truth"] for r in era), len(era)),
        "top-1": pct(sum(r["top1"] for r in ans), len(ans)),
        "top-3": pct(sum(r["top3"] for r in ans), len(ans)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public")
    ap.add_argument("--rerank", action="store_true", help="add the visual re-rank step (calls the API)")
    args = ap.parse_args()
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    readings = json.loads((data / "readings.json").read_text(encoding="utf-8"))
    model = None
    if args.rerank:
        from coinid.providers import make_vision
        model = make_vision()

    out_dir = Path(__file__).parent
    results = {}
    for use_d in (False, True):
        rows = evaluate(manifest, readings, data, use_d, model)
        label = "with diameter" if use_d else "without diameter"
        results[label] = summarize(rows)
        with open(out_dir / f"results_{'diam' if use_d else 'nodiam'}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    lines = [f"# Evaluation ({date.today()}, {'with' if args.rerank else 'without'} visual re-rank)", "",
             "| setting | photos | era accuracy | top-1 | top-3 |", "|---|---|---|---|---|"]
    for label, s in results.items():
        lines.append(f"| {label} | {s['photos']} | {s['era accuracy']} | {s['top-1']} | {s['top-3']} |")
    if model is not None:
        lines += ["", f"API usage for re-rank: {model.usage}"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
