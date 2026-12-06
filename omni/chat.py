"""Single chat path shared by server, CLI and voice loop."""
from __future__ import annotations

import json
from typing import Iterator, NamedTuple

import httpx

from omni import cloud, registry

# Key sampling llama-server hiểu (OpenAI + riêng llama.cpp). Whitelist để client
# không đè model/messages/stream; không set → bỏ khỏi payload, llama-server tự mặc định.
SAMPLING = frozenset({
    "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "repeat_last_n",
    "presence_penalty", "frequency_penalty", "seed", "n_predict", "max_tokens",
    "stop", "ignore_eos", "logit_bias", "grammar", "json_schema", "cache_prompt",
})


# Field chuyển tiếp được ngoài sampling: function calling.
FORWARD = SAMPLING | {"tools", "tool_choice"}

THINKING = "thinking"
CONTENT = "content"
TOOL_CALLS = "tool_calls"
FINISH = "finish"


class Chunk(NamedTuple):
    """Một mẩu stream có kiểu. text: str thường; tool_calls = JSON list của delta đó."""
    kind: str
    text: str


def _reasoning(d: dict) -> str:
    # llama-server: reasoning_content; build cũ hơn / vài client: reasoning
    return d.get("reasoning_content") or d.get("reasoning") or ""


def _json_body(r: httpx.Response) -> dict:
    """9router trả non-stream kèm đuôi `data: [DONE]` (content-type SSE) → cắt đuôi rồi parse."""
    txt = r.text
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        cut = txt.find("data:")
        return json.loads(txt[:cut].rstrip() if cut > 0 else txt)


def _local_headers(runtime, model_id: str) -> dict:
    """llama-server spawn kèm --api-key ngẫu nhiên → request nội bộ phải có Bearer."""
    fn = getattr(runtime, "api_key", None)
    key = fn(model_id) if callable(fn) else ""
    return {"Authorization": f"Bearer {key}"} if key else {}


def _derived(runtime, model_id: str) -> dict:
    """Entry Modelfile (base/params/system) của model dẫn xuất; model thường → {}."""
    md = getattr(getattr(runtime, "config", None), "models_dir", None)
    if not md:
        return {}
    return registry.manifest(md).get(model_id) or {}


def complete(runtime, model_id: str, messages: list, stream: bool = False,
             opts: dict | None = None, client: httpx.Client | None = None,
             meta: dict | None = None, token: str | None = None) -> str | Iterator[Chunk]:
    """Non-stream trả content; stream trả Chunk. meta (nếu truyền) nhận usage/tool_calls/finish_reason."""
    remote = model_id in cloud.public_models() or not runtime.is_local(model_id)
    # ^ id công khai cloud THẮNG tên trùng: model local không thể chiếm id cloud (2 làn tách hẳn)
    entry = {} if remote else _derived(runtime, model_id)  # Modelfile chỉ áp cho làn local
    if entry.get("params"):  # default của Modelfile — opts của client (nếu có) thắng
        opts = {**entry["params"], **(opts or {})}
    if entry.get("system") and not any(m.get("role") == "system" for m in messages):
        messages = [{"role": "system", "content": entry["system"]}, *messages]
    # model trả tiền → gateway, không spawn llama-server
    hdr: dict | None = None
    if remote:
        base_url, c = cloud.api_base(), (client or cloud.client(token=token))
        # relay (máy end user): server chủ tự chọn nguồn; gateway (máy chủ): chuỗi dự phòng nội bộ
        targets = cloud.targets(model_id) if cloud.mode() == "gateway" else [model_id]
    else:
        base_url = runtime.ensure(model_id)
        hdr = _local_headers(runtime, model_id)
        c = client or httpx.Client(timeout=600, headers=hdr)
        targets = [model_id]
    payload = {"model": model_id, "messages": messages, "stream": stream}
    if stream:
        payload["stream_options"] = {"include_usage": True}  # usage ở chunk cuối (choices=[])
    payload |= {k: v for k, v in (opts or {}).items() if k in FORWARD and v is not None}
    if not stream:
        return _post_fallback(c, base_url, payload, targets, meta, headers=hdr)
    if len(targets) == 1:
        return _stream(c, base_url, payload, meta, headers=hdr)
    return _stream_fallback(c, base_url, payload, targets, meta, headers=hdr)


def _parse_chat(body: dict, meta: dict | None) -> str:
    choice = body["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    if meta is not None:
        meta.update(content=content, reasoning_content=_reasoning(msg),
                    tool_calls=msg.get("tool_calls") or [],
                    usage=body.get("usage") or {}, finish_reason=choice.get("finish_reason"))
    return content


def _status_error(r: httpx.Response) -> httpx.HTTPStatusError:
    try:
        r.raise_for_status()
    except httpx.HTTPStatusError as e:  # noqa: PERF203 — chỉ dùng để dựng lỗi cuối cùng
        return e
    return httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)


def _post_fallback(c: httpx.Client, base_url: str, payload: dict, targets: list[str],
                   meta: dict | None, headers: dict | None = None) -> str:
    """Thử lần lượt từng nguồn: hết token/quota/quá tải/sai model → nguồn kế; hết nguồn mới ném lỗi."""
    last: Exception | None = None
    for target in targets:
        payload["model"] = target
        try:
            r = c.post(f"{base_url}/v1/chat/completions", json=payload, headers=headers)
        except httpx.HTTPError as e:  # mạng đứt — thử nguồn sau (cùng gateway nên hiếm)
            last = e
            continue
        if r.status_code in cloud.RETRY_STATUS:
            last = _status_error(r)
            continue
        r.raise_for_status()
        if meta is not None:
            meta["upstream"] = target
        return _parse_chat(_json_body(r), meta)
    raise last or RuntimeError("mọi nguồn cloud đều lỗi")


def _stream_fallback(c: httpx.Client, base_url: str, payload: dict, targets: list[str],
                     meta: dict | None, headers: dict | None = None) -> Iterator[Chunk]:
    last: Exception | None = None
    for target in targets:
        payload["model"] = target
        with c.stream("POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers) as r:
            if not r.is_success:
                r.read()
                last = _status_error(r)
            else:
                if meta is not None:
                    meta["upstream"] = target
                yield from _iter_stream(r, meta)
                return
    raise last or RuntimeError("mọi nguồn cloud đều lỗi")


def embed(runtime, model_id: str, texts: list[str], client: httpx.Client | None = None) -> dict:
    """POST /v1/embeddings lên llama-server (model spawn với --embeddings --pooling last)."""
    base_url = runtime.ensure(model_id, extra_args=("--embeddings", "--pooling", "last"))
    hdr = _local_headers(runtime, model_id)
    c = client or httpx.Client(timeout=300, headers=hdr)
    r = c.post(f"{base_url}/v1/embeddings", json={"input": texts}, headers=hdr)
    r.raise_for_status()
    return r.json()


def _stream(client: httpx.Client, base_url: str, payload: dict,
            meta: dict | None = None, headers: dict | None = None) -> Iterator[Chunk]:
    with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers) as r:
        if not r.is_success:
            r.read()  # đọc body NGAY trong context: ra ngoài là response đóng, .text ném ResponseNotRead
            r.raise_for_status()
        yield from _iter_stream(r, meta)


def _iter_stream(r: httpx.Response, meta: dict | None) -> Iterator[Chunk]:
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            body = json.loads(data)
            if meta is not None and body.get("usage"):
                meta["usage"] = body["usage"]
            choices = body.get("choices") or []  # chunk usage-only của llama-server có choices rỗng
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            # delta đầu tiên hay có content=null → lọc theo giá trị thật, không theo key
            think = _reasoning(delta)
            if think:
                yield Chunk(THINKING, think)
            if delta.get("content"):
                yield Chunk(CONTENT, delta["content"])
            if delta.get("tool_calls"):
                yield Chunk(TOOL_CALLS, json.dumps(delta["tool_calls"], ensure_ascii=False))
            if choice.get("finish_reason"):
                if meta is not None:
                    meta["finish_reason"] = choice["finish_reason"]
                yield Chunk(FINISH, choice["finish_reason"])
