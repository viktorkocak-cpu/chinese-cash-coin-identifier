# Chinese cash coin identifier

Identify a Chinese cast cash coin from a photo: read the inscription, find the matching
types in a catalogue, and separate look-alike varieties by size, script and a visual
comparison with reference photos.

The public demo covers the **Northern Song dynasty (960–1127)**, the period with the
largest variety of calligraphy on cash coins, using CC0 reference photos from Wikimedia Commons.

## Why not just image embeddings?

The first idea for "identify X from a photo" is usually: embed the photo, find the nearest
catalogue image. For cash coins that works poorly:

- **The identity is in the text.** Four characters name the era (e.g. 元豐 *Yuan Feng*, 1078–85)
  and the denomination. Hundreds of types look almost identical as images.
- **Reference images look nothing like user photos.** Catalogues use black-and-white ink rubbings or
  studio shots; users upload phone photos of corroded bronze.
- **Varieties differ in details the image doesn't carry.** Two types can share an inscription and differ
  only by diameter (25 mm vs 28 mm) or a dot on the reverse.

So the system reads first and compares pictures last:

```mermaid
flowchart LR
    A[Photo: obverse + optional reverse] --> B[1. Read<br/>vision LLM, structured output:<br/>character at each position, script, metal, reverse]
    B --> C[2. Resolve in code<br/>reading order, era, denomination]
    C --> D[3. Retrieve<br/>catalogue types with the same era,<br/>scored by suffix, script, diameter, reverse]
    D --> E{Close<br/>candidates?}
    E -- yes --> F[4. Visual re-rank<br/>LLM compares calligraphy<br/>with reference photos]
    E -- no --> G[Top 3 + what to measure next]
    F --> G
```

Design choices:

- **The model does perception, code does logic.** The model reports *which character is at which position*;
  code tries both traditional reading orders (top-bottom-right-left and clockwise) against a table of era
  names. That keeps the numismatic rules testable and stops the model from "recognising" a famous coin it
  didn't actually read.
- **Structured output through tool use**, so every reading has the same schema.
- **The pipeline says what's missing.** If the top candidates differ only in size, the answer asks for the
  diameter instead of guessing.
- **Cost:** one model call per identification, one or two more only when candidates tie. Runs on free tiers
  (Gemini, OpenRouter) or on Claude.

## Evaluation

Leave-one-out on the public set: each photo is removed from the catalogue and used as a query.
The ground truth (Schjöth catalogue number, casting years, diameter) comes from the photo's
file name, not from the model.

| metric | meaning |
|---|---|
| era accuracy | step 1 read the right era (photos whose years determine the era) |
| top-1 / top-3 | the right Schjöth type is the first / among the first three candidates (only photos whose type still has another photo in the catalogue) |

Each metric is reported with and without the diameter, to show what the measurement adds.

**Results:** not published yet. Run the pipeline below; it writes `eval/results.md`.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/fetch_commons.py --out data/public      # ~100 CC0 photos + labels from file names
export GEMINI_API_KEY=...                              # or OPENROUTER_API_KEY / ANTHROPIC_API_KEY
python scripts/annotate.py --data data/public          # one model call per photo, cached in readings.json
python scripts/build_catalog.py --data data/public     # catalogue.json: one entry per Schjöth type
python eval/run_eval.py --data data/public             # leave-one-out, no extra API calls
python eval/run_eval.py --data data/public --rerank    # + visual re-rank (extra calls)
python app.py                                          # Gradio UI on http://localhost:7860
pytest                                                 # unit tests, no network needed
```

### Model providers

| provider | key variable | default model | cost |
|---|---|---|---|
| `gemini` | `GEMINI_API_KEY` | `gemini-3.8-flash` | free tier with rate limits |
| `openrouter` | `OPENROUTER_API_KEY` | `qwen/qwen2.5-vl-72b-instruct:free` | free models, 50 requests/day without credits |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` | paid |

The provider is picked from whichever key is set, or explicitly with `COINID_PROVIDER`; the model with
`COINID_MODEL`. Claude uses forced tool calls for structured output; the OpenAI-compatible providers are
asked for JSON and the reply is parsed defensively (one retry on invalid JSON). The evaluation script works
with any provider, so they can be compared on the same photos.

## Data and licensing

- **Reference photos:** [Gary Lee Todd collection](https://commons.wikimedia.org/wiki/Category:Coins_of_China_in_collection_of_Prof._Gary_Lee_Todd)
  on Wikimedia Commons, released under **CC0**. `fetch_commons.py` downloads only files whose licence is CC0
  or public domain and records author, licence and source URL for each.
- **Era table** (`coinid/reign_titles.py`): historical facts compiled for this project.
- **No content from copyrighted catalogues is included.** If you own a reference book, you can build a
  private catalogue in the same JSON schema (`coinid/catalog.py`) and point the app at it with
  `COINID_CATALOG=path/to/catalog.json`. `data/private/` is git-ignored. Retrieval matches on the pinyin of the
  inscription, so a private catalogue can cover any dynasty, not only the Northern Song.
- Code: MIT licence.

## Limitations

- **Type, not variety.** The public set identifies the type (era, script, size, Schjöth number). Fine
  varieties need a full catalogue.
- **Small evaluation set.** About 100 photos, many types with a single photo. Treat the numbers as a smoke
  test, not a benchmark.
- **The same model annotates references and reads queries.** Its systematic mistakes (e.g. regular vs.
  running script) can cancel out in the evaluation and look better than they would against human labels.
- **No authentication.** Cash coins are widely faked; the tool says what a coin depicts, not whether it is genuine.

## Project layout

```
coinid/            reader (vision model + reading-order logic), retrieval, re-rank, pipeline, schemas
scripts/           fetch_commons.py, annotate.py, build_catalog.py
eval/run_eval.py   leave-one-out evaluation
app.py             Gradio UI (works on Hugging Face Spaces)
tests/             unit tests with a fake vision model
```

## Deploying to Hugging Face Spaces

Create a Gradio Space, push this repo together with `data/public/` (images, `catalog.json`), and add this
header to the Space's README:

```yaml
---
title: Chinese cash coin identifier
sdk: gradio
app_file: app.py
---
```

Users pick a provider and paste their own key; it is used for the request only and not stored.
