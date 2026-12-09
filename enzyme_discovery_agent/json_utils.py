"""Safe, non-greedy JSON object extraction helpers for LLM responses."""
from __future__ import annotations

import json


def extract_first_json_object(text: str) -> dict | None:
    """Return the first valid JSON dict decoded from ``text`` using ``raw_decode``.

    Unlike greedy ``re.search(r"\\{.*\\}", text, re.DOTALL)``, this handles
    trailing prose or additional braces after the JSON payload without failing
    with ``JSONDecodeError: Extra data``.
    """
    if not text or not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    pos = 0
    length = len(text)
    while pos < length:
        start = text.find("{", pos)
        if start == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            return obj
        pos = start + 1
    return None
