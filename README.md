# FastAPI Streaming API Demo

A lightweight, production-oriented demo of **Streaming APIs** built with **FastAPI**, covering the three most common HTTP streaming patterns used in AI Agent and backend services:

1. **Server-Sent Events (`text/event-stream`)** — LLM-style token-by-token streaming (`POST /api/stream/chat` & `GET /api/stream/sse`) with structured `start` / `token` / `done` / `[DONE]` frames and optional OpenAI-compatible upstream passthrough.
2. **NDJSON (`application/x-ndjson`)** — Streaming structured JSON lines (`GET /api/stream/ndjson`) for real-time Agent execution step logs or large dataset exports.
3. **Chunked Plain Text (`text/plain`)** — Minimal incremental text stream (`GET /api/stream/text`).

Includes a built-in browser playground at `/` to watch tokens arrive live and test client cancellation, plus automated tests with `pytest`.

---

## Project Structure

```text
fastapi-streaming-demo/
├── app/
│   ├── main.py          # FastAPI routes, CORS, and StreamingResponse endpoints
│   ├── schemas.py       # Pydantic request validation models
│   ├── streaming.py     # Async generators, SSE framing, disconnect handling, optional upstream LLM proxy
│   └── static/
│       └── index.html   # Interactive browser client (SSE / NDJSON / Plain Text + Stop button)
├── tests/
│   └── test_streaming.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

- **Interactive Playground**: open http://127.0.0.1:8000
- **OpenAPI / Swagger Docs**: open http://127.0.0.1:8000/docs

---

## Testing the Streaming Endpoints with `curl`

Use `-N` (`--no-buffer`) so `curl` prints each chunk as soon as it arrives.

### 1. LLM-style SSE Stream (`POST /api/stream/chat`)

```bash
curl -N -X POST http://127.0.0.1:8000/api/stream/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain how FastAPI streaming works", "delay_ms": 40}'
```

Sample SSE output:

```text
id: 0
event: start
data: {"stream_id": "stream_a1b2c3d4e5", "model": "demo-agent-stream", "mode": "simulated", "total_chunks_estimate": 62}

id: 1
event: token
data: {"stream_id": "stream_a1b2c3d4e5", "index": 1, "delta": "Recei"}
...
id: 63
event: done
data: {"stream_id": "stream_a1b2c3d4e5", "finish_reason": "stop", "chunks_emitted": 62, "elapsed_ms": 2540.2}

data: [DONE]
```

> **Optional Real LLM Streaming**: Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`) in your environment and pass `"use_upstream": true, "model": "gpt-4o-mini"` to stream real tokens from any OpenAI-compatible API.

### 2. EventSource-friendly SSE Stream (`GET /api/stream/sse`)

```bash
curl -N "http://127.0.0.1:8000/api/stream/sse?prompt=Hello+SSE&delay_ms=40"
```

### 3. Structured Agent Step Stream (`GET /api/stream/ndjson`)

```bash
curl -N "http://127.0.0.1:8000/api/stream/ndjson?task=Verify+agent+output&steps=5&delay_ms=150"
```

### 4. Chunked Plain Text (`GET /api/stream/text`)

```bash
curl -N "http://127.0.0.1:8000/api/stream/text?count=5&delay_ms=150"
```

---

## Key Implementation Highlights

- **Non-blocking Async Generators**: Every streaming route uses `async def` generators (`AsyncIterator[str]`) with `await asyncio.sleep(...)` / async `httpx` streaming so the ASGI event loop stays responsive under concurrent clients.
- **Anti-Buffering Headers**: Sets `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no` to prevent reverse proxies (e.g., Nginx) from buffering SSE chunks.
- **Graceful Client Disconnect Handling**: Checks `await request.is_disconnected()` before emitting chunks and catches `asyncio.CancelledError` so aborted streams immediately stop generation and release upstream connections.

---

## Run Automated Tests

```bash
pytest -v
```
