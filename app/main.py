from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

from app.schemas import ChatStreamRequest
from app.streaming import (
    SSE_HEADERS,
    stream_agent_steps_ndjson,
    stream_plain_text,
    stream_simulated_chat_sse,
    stream_upstream_openai_sse,
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(
    title="FastAPI Streaming API Demo",
    description=(
        "Demonstrates HTTP streaming patterns in FastAPI: Server-Sent Events (SSE) for LLM/Agent "
        "token streaming, NDJSON for structured event logs, and plain-text chunked responses."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    """Serve a lightweight interactive playground for testing all streaming endpoints."""
    return HTMLResponse(INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.post("/api/stream/chat", tags=["streaming"])
async def stream_chat_post(payload: ChatStreamRequest, request: Request) -> StreamingResponse:
    """Stream LLM-style tokens over Server-Sent Events (SSE) via POST."""
    if payload.use_upstream:
        generator = stream_upstream_openai_sse(
            request=request,
            prompt=payload.prompt,
            model=payload.model,
        )
    else:
        generator = stream_simulated_chat_sse(
            request=request,
            prompt=payload.prompt,
            model=payload.model,
            delay_ms=payload.delay_ms,
        )
    return StreamingResponse(generator, media_type="text/event-stream", headers=SSE_HEADERS)


@app.get("/api/stream/sse", tags=["streaming"])
async def stream_chat_get(
    request: Request,
    prompt: str = Query(
        default="Explain how FastAPI StreamingResponse works.",
        min_length=1,
        max_length=2000,
    ),
    delay_ms: int = Query(default=45, ge=0, le=1000),
) -> StreamingResponse:
    """Browser EventSource-friendly GET SSE endpoint."""
    generator = stream_simulated_chat_sse(
        request=request,
        prompt=prompt,
        delay_ms=delay_ms,
    )
    return StreamingResponse(generator, media_type="text/event-stream", headers=SSE_HEADERS)


@app.get("/api/stream/ndjson", tags=["streaming"])
async def stream_ndjson(
    request: Request,
    task: str = Query(default="Evaluate agent trajectory", min_length=1, max_length=500),
    steps: int = Query(default=5, ge=1, le=20),
    delay_ms: int = Query(default=120, ge=0, le=1000),
) -> StreamingResponse:
    """Stream newline-delimited JSON (NDJSON) records representing agent execution progress."""
    generator = stream_agent_steps_ndjson(
        request=request,
        task=task,
        steps=steps,
        delay_ms=delay_ms,
    )
    return StreamingResponse(
        generator,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/stream/text", tags=["streaming"])
async def stream_text(
    request: Request,
    count: int = Query(default=5, ge=1, le=50),
    delay_ms: int = Query(default=100, ge=0, le=1000),
) -> StreamingResponse:
    """Minimal plain-text chunked HTTP stream."""
    generator = stream_plain_text(request=request, count=count, delay_ms=delay_ms)
    return StreamingResponse(
        generator,
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
