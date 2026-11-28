"""Single chat path shared by server, CLI and voice loop."""
from __future__ import annotations

import json
from typing import Iterator

import httpx


def complete(runtime, model_id: str, messages: list, stream: bool = False,
             client: httpx.Client | None = None) -> str | Iterator[str]:
    base_url = runtime.ensure(model_id)
    c = client or httpx.Client(timeout=600)
    payload = {"model": model_id, "messages": messages, "stream": stream}
    if not stream:
        r = c.post(f"{base_url}/v1/chat/completions", json=payload)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    return _stream(c, base_url, payload)


def _stream(client: httpx.Client, base_url: str, payload: dict) -> Iterator[str]:
    with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            delta = json.loads(data)["choices"][0].get("delta", {})
            if delta.get("content") is not None:
                yield delta["content"]
