from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_playground_html_served() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "FastAPI Streaming API Demo" in resp.text


def test_post_chat_sse_stream() -> None:
    events: list[tuple[str, str]] = []
    with client.stream(
        "POST",
        "/api/stream/chat",
        json={"prompt": "Hello FastAPI SSE", "delay_ms": 0},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"

        current_event = "message"
        for line in resp.iter_lines():
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                events.append((current_event, line.split(":", 1)[1].strip()))
                current_event = "message"

    event_names = [name for name, _ in events]
    assert event_names[0] == "start"
    assert "token" in event_names
    assert "done" in event_names
    assert events[-1][1] == "[DONE]"

    assembled = "".join(
        json.loads(data)["delta"] for name, data in events if name == "token"
    )
    assert "Hello FastAPI SSE" in assembled
    assert "StreamingResponse" in assembled


def test_get_sse_stream() -> None:
    with client.stream(
        "GET",
        "/api/stream/sse",
        params={"prompt": "Quick GET SSE check", "delay_ms": 0},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    assert "event: start" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "data: [DONE]" in body


def test_ndjson_agent_steps_stream() -> None:
    records: list[dict] = []
    with client.stream(
        "GET",
        "/api/stream/ndjson",
        params={"task": "Audit eval bundle", "steps": 4, "delay_ms": 0},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/x-ndjson")
        for line in resp.iter_lines():
            if line.strip():
                records.append(json.loads(line))

    assert len(records) == 4
    assert records[0]["step"] == 1
    assert records[0]["task"] == "Audit eval bundle"
    assert records[-1]["step"] == 4
    assert records[-1]["status"] == "completed"


def test_plain_text_stream() -> None:
    with client.stream(
        "GET",
        "/api/stream/text",
        params={"count": 3, "delay_ms": 0},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/plain")
        lines = [line for line in resp.iter_lines() if line.strip()]

    assert len(lines) == 3
    assert lines[0] == "[chunk 1/3] FastAPI streaming line 1"
    assert lines[-1] == "[chunk 3/3] FastAPI streaming line 3"


def test_chat_stream_validation_rejects_empty_prompt() -> None:
    resp = client.post("/api/stream/chat", json={"prompt": ""})
    assert resp.status_code == 422
