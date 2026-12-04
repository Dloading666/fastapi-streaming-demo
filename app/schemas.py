from __future__ import annotations

from pydantic import BaseModel, Field


class ChatStreamRequest(BaseModel):
    """Request payload for the LLM-style SSE streaming endpoint."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User prompt to stream a response for.",
        examples=["Explain how FastAPI StreamingResponse works in AI agents."],
    )
    delay_ms: int = Field(
        default=45,
        ge=0,
        le=1000,
        description="Simulated token generation delay in milliseconds (0-1000).",
    )
    model: str = Field(
        default="demo-agent-stream",
        min_length=1,
        max_length=100,
        description="Model identifier (uses OpenAI-compatible upstream if OPENAI_API_KEY is set and use_upstream=True).",
    )
    use_upstream: bool = Field(
        default=False,
        description="When true and OPENAI_API_KEY is configured, proxies streaming tokens from an OpenAI-compatible API.",
    )
