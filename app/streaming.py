from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import Request

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # Disable Nginx/proxy buffering for real-time streaming
}


def format_sse(data: dict[str, Any] | str, event: str | None = None, event_id: str | None = None) -> str:
    """Format a Server-Sent Events (SSE) frame according to the W3C specification."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event is not None:
        lines.append(f"event: {event}")
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    for line in payload.splitlines() or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def _build_demo_tokens(prompt: str) -> list[str]:
    """Generate deterministic token chunks for zero-config local streaming demos."""
    text = (
        f"Received prompt: \"{prompt.strip()}\"\n\n"
        "Here is how this FastAPI Streaming API works under the hood:\n"
        "1. An async generator yields chunks incrementally via `yield` instead of buffering the full response.\n"
        "2. FastAPI wraps the generator in `StreamingResponse` with HTTP chunked transfer encoding.\n"
        "3. SSE (`text/event-stream`) frames each token with `event:` and `data:` fields plus `X-Accel-Buffering: no`.\n"
        "4. The server checks `await request.is_disconnected()` and catches `asyncio.CancelledError` so aborted streams release resources immediately."
    )
    # Split into small natural token-like chunks while preserving whitespace/newlines
    tokens: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in (" ", "\n") or len(buf) >= 5:
            tokens.append(buf)
            buf = ""
    if buf:
        tokens.append(buf)
    return tokens


async def stream_simulated_chat_sse(
    request: Request,
    prompt: str,
    model: str = "demo-agent-stream",
    delay_ms: int = 45,
) -> AsyncIterator[str]:
    """Stream an LLM-style chat response over Server-Sent Events (SSE)."""
    stream_id = f"stream_{uuid.uuid4().hex[:10]}"
    started_at = time.perf_counter()
    tokens = _build_demo_tokens(prompt)
    delay_sec = delay_ms / 1000.0

    yield format_sse(
        {
            "stream_id": stream_id,
            "model": model,
            "mode": "simulated",
            "total_chunks_estimate": len(tokens),
        },
        event="start",
        event_id="0",
    )

    emitted = 0
    try:
        for idx, token in enumerate(tokens, start=1):
            if await request.is_disconnected():
                return

            if delay_sec > 0:
                await asyncio.sleep(delay_sec)

            emitted += 1
            yield format_sse(
                {
                    "stream_id": stream_id,
                    "index": idx,
                    "delta": token,
                },
                event="token",
                event_id=str(idx),
            )

        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 1)
        yield format_sse(
            {
                "stream_id": stream_id,
                "finish_reason": "stop",
                "chunks_emitted": emitted,
                "elapsed_ms": elapsed_ms,
            },
            event="done",
            event_id=str(emitted + 1),
        )
        yield format_sse("[DONE]")
    except asyncio.CancelledError:
        # Client closed the connection mid-stream; exit cleanly.
        return


async def stream_upstream_openai_sse(
    request: Request,
    prompt: str,
    model: str,
) -> AsyncIterator[str]:
    """Optional passthrough streaming from an OpenAI-compatible Chat Completions API."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    stream_id = f"stream_{uuid.uuid4().hex[:10]}"

    if not api_key:
        yield format_sse(
            {"error": "OPENAI_API_KEY is not set. Set use_upstream=false to use the local demo stream."},
            event="error",
        )
        return

    yield format_sse(
        {"stream_id": stream_id, "model": model, "mode": "upstream"},
        event="start",
        event_id="0",
    )

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }

    emitted = 0
    started_at = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            async with client.stream("POST", f"{base_url}/chat/completions", headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    yield format_sse(
                        {"error": f"Upstream HTTP {resp.status_code}", "detail": body[:300]},
                        event="error",
                    )
                    return

                async for line in resp.aiter_lines():
                    if await request.is_disconnected():
                        return
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                        delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    except (ValueError, KeyError, IndexError):
                        continue
                    if delta:
                        emitted += 1
                        yield format_sse(
                            {"stream_id": stream_id, "index": emitted, "delta": delta},
                            event="token",
                            event_id=str(emitted),
                        )

        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 1)
        yield format_sse(
            {
                "stream_id": stream_id,
                "finish_reason": "stop",
                "chunks_emitted": emitted,
                "elapsed_ms": elapsed_ms,
            },
            event="done",
            event_id=str(emitted + 1),
        )
        yield format_sse("[DONE]")
    except asyncio.CancelledError:
        return
    except httpx.HTTPError as exc:
        yield format_sse({"error": f"Upstream request failed: {exc}"}, event="error")


async def stream_agent_steps_ndjson(
    request: Request,
    task: str,
    steps: int = 5,
    delay_ms: int = 120,
) -> AsyncIterator[str]:
    """Stream structured newline-delimited JSON (NDJSON) representing Agent execution steps."""
    step_templates = [
        ("plan", "Decomposing task into executable subtasks"),
        ("retrieve", "Searching knowledge base for relevant context"),
        ("tool_call", "Executing structured validation against data source"),
        ("verify", "Cross-checking intermediate outputs for consistency"),
        ("synthesize", "Drafting final structured answer"),
        ("audit", "Running final safety and schema checks"),
    ]
    delay_sec = delay_ms / 1000.0
    try:
        for i in range(steps):
            if await request.is_disconnected():
                return
            if delay_sec > 0:
                await asyncio.sleep(delay_sec)
            phase, message = step_templates[i % len(step_templates)]
            record = {
                "step": i + 1,
                "total_steps": steps,
                "phase": phase,
                "status": "completed" if i + 1 == steps else "running",
                "task": task,
                "message": message,
                "timestamp": round(time.time(), 3),
            }
            yield json.dumps(record, ensure_ascii=False) + "\n"
    except asyncio.CancelledError:
        return


async def stream_plain_text(
    request: Request,
    count: int = 5,
    delay_ms: int = 100,
) -> AsyncIterator[str]:
    """Stream plain-text chunks over HTTP chunked transfer encoding."""
    delay_sec = delay_ms / 1000.0
    try:
        for i in range(1, count + 1):
            if await request.is_disconnected():
                return
            if delay_sec > 0:
                await asyncio.sleep(delay_sec)
            yield f"[chunk {i}/{count}] FastAPI streaming line {i}\n"
    except asyncio.CancelledError:
        return
