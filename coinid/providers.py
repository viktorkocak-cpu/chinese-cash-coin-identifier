"""Vision-model providers.

`ClaudeVision` (reader.py) uses the Anthropic API with forced tool use.
`OpenAICompatVision` talks to any OpenAI-compatible endpoint and asks for JSON in the prompt,
which covers providers with free tiers:

  gemini      Google Gemini API (free tier with rate limits)      key: GEMINI_API_KEY
  openrouter  OpenRouter ":free" models, e.g. Qwen VL             key: OPENROUTER_API_KEY

`make_vision()` picks the provider from COINID_PROVIDER, or from whichever API key is set.
"""
from __future__ import annotations

import base64
import json
import os
import re

from .reader import READ_PROMPT, READ_TOOL, ClaudeVision

PRESETS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "model": "gemini-3.8-flash", "key_env": "GEMINI_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1",
                   "model": "qwen/qwen2.5-vl-72b-instruct:free", "key_env": "OPENROUTER_API_KEY"},
}


def _schema_text(schema: dict) -> str:
    lines = []
    for name, spec in schema["properties"].items():
        kind = spec.get("type")
        enum = f" one of {spec['enum']}" if "enum" in spec else ""
        lines.append(f'  "{name}": {kind}{enum} - {spec.get("description", "")}')
    return "{\n" + "\n".join(lines) + "\n}"


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates ```json fences and prose)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError(f"no JSON object in model reply: {text[:200]!r}")


def _img(b: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}


class OpenAICompatVision:
    def __init__(self, api_key: str, base_url: str, model: str, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=base_url)
        self.client, self.model = client, model
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def _ask_json(self, content: list) -> dict:
        last_err = None
        for _ in range(2):  # one retry if the reply is not valid JSON
            resp = self.client.chat.completions.create(
                model=self.model, temperature=0, max_tokens=1000,
                messages=[{"role": "user", "content": content}])
            self.usage["calls"] += 1
            if getattr(resp, "usage", None):
                self.usage["input_tokens"] += resp.usage.prompt_tokens or 0
                self.usage["output_tokens"] += resp.usage.completion_tokens or 0
            try:
                return parse_json_object(resp.choices[0].message.content)
            except ValueError as e:
                last_err = e
        raise last_err

    def read(self, images: list[bytes]) -> dict:
        prompt = (READ_PROMPT.replace("Call the report_coin_reading tool.", "")
                  + "\nAnswer with ONLY a JSON object with these keys:\n" + _schema_text(READ_TOOL["input_schema"]))
        return self._ask_json([_img(b) for b in images] + [{"type": "text", "text": prompt}])

    def choose(self, query_images, candidates) -> list[str]:
        ids = [c[0] for c in candidates]
        content = [{"type": "text", "text": "QUERY COIN (obverse, then reverse if present):"}]
        content += [_img(b) for b in query_images]
        for cid, imgs, text in candidates:
            content.append({"type": "text", "text": f"CANDIDATE {cid}: {text}".strip()})
            content += [_img(b) for b in imgs[:2]]
        content.append({"type": "text", "text": (
            "Candidates share (nearly) the same inscription. Reference images may be photos or black-and-white "
            "ink rubbings, so ignore colour and patina. Using the descriptions and the calligraphy details, rank the "
            "candidates from most to least similar to the query coin. Answer with ONLY a JSON object: "
            '{"ranking": [candidate ids, best first], "reason": "short"}. Valid ids: ' + ", ".join(ids))})
        ranking = [str(i) for i in self._ask_json(content).get("ranking", [])]
        return [i for i in ranking if i in ids] + [i for i in ids if i not in ranking]


def make_vision(provider: str | None = None, api_key: str | None = None, model: str | None = None):
    """Build a VisionModel. provider: 'anthropic' | 'gemini' | 'openrouter' | None (auto from env)."""
    provider = (provider or os.environ.get("COINID_PROVIDER") or "").lower() or None
    if provider is None:
        for name, env in (("gemini", "GEMINI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY"),
                          ("anthropic", "ANTHROPIC_API_KEY")):
            if os.environ.get(env):
                provider = name
                break
    if provider in (None, "anthropic"):
        kw = {"model": model or os.environ.get("COINID_MODEL")} if (model or os.environ.get("COINID_MODEL")) else {}
        return ClaudeVision(api_key=api_key, **kw)
    if provider not in PRESETS:
        raise ValueError(f"unknown provider {provider!r}; use anthropic, gemini or openrouter")
    p = PRESETS[provider]
    key = api_key or os.environ.get(p["key_env"])
    if not key:
        raise ValueError(f"set {p['key_env']} or paste a key for {provider}")
    return OpenAICompatVision(key, p["base_url"], model or os.environ.get("COINID_MODEL") or p["model"])
