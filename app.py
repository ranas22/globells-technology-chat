"""Globells Technology Chat — Self-contained FastAPI + NVIDIA NIM server for Render."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

MODEL_ALIASES: dict[str, str] = {
    "default": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nemotron": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "lightning": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "fast": "nvidia/nemotron-3.5-bolt-e4b",
    "bolt": "nvidia/nemotron-3.5-bolt-e4b",
    "ultra": "nvidia/nemotron-3-ultra-550b-a55b",
    "reasoning": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "mistral": "mistralai/mistral-large-4-1t-a52b",
    "mistral-large": "mistralai/mistral-large-4-1t-a52b",
    "kimi": "moonshotai/kimi-k3.1-pro",
    "coder": "bigcode/starcoder2-15b",
    "glm": "z-ai/glm-5.3-flash",
}


def resolve_model(model: str | None) -> str:
    if not model or not model.strip():
        return DEFAULT_MODEL
    cleaned = model.strip()
    return MODEL_ALIASES.get(cleaned.lower(), cleaned)


def get_openai_client() -> OpenAI:
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="NVIDIA_API_KEY environment variable is not configured.",
        )
    base_url = os.getenv("NVIDIA_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    return OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)


class ChatMessage(BaseModel):
    role: str
    content: str


class SimpleChatRequest(BaseModel):
    prompt: str | None = None
    messages: list[ChatMessage] | None = None
    system_prompt: str | None = None
    model: str | None = Field(default=None)
    temperature: float | None = 0.2
    top_p: float | None = 0.7
    max_tokens: int | None = 1024


class OpenAIChatRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: list[ChatMessage]
    temperature: float | None = 0.2
    top_p: float | None = 0.7
    max_tokens: int | None = 1024
    stream: bool = False


app = FastAPI(
    title="Globells Technology Chat",
    version="1.0.0",
    description="Globells Technology Chat — Live AI Chat & OpenAI-compatible API powered by NVIDIA NIM.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def chat_ui() -> HTMLResponse:
    index_file = Path(__file__).parent / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Chat UI not found.")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": "Globells Technology Chat",
        "default_model": DEFAULT_MODEL,
        "aliases": MODEL_ALIASES,
    }


@app.get("/models")
def models(live: bool = Query(default=False)) -> dict[str, Any]:
    result: dict[str, Any] = {"default_model": DEFAULT_MODEL, "aliases": MODEL_ALIASES}
    if live:
        client = get_openai_client()
        result["live_models"] = [item.id for item in client.models.list().data]
    return result


@app.get("/v1/models")
def openai_list_models() -> dict[str, Any]:
    now = int(time.time())
    unique_ids = list(dict.fromkeys([*MODEL_ALIASES.keys(), *MODEL_ALIASES.values()]))
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": now, "owned_by": "globells-nvidia-nim"}
            for mid in unique_ids
        ],
    }


@app.post("/chat")
def chat(req: SimpleChatRequest) -> dict[str, str]:
    resolved = resolve_model(req.model)
    msgs: list[dict[str, str]] = []
    if req.messages:
        msgs = [m.model_dump() for m in req.messages]
        if req.system_prompt and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": req.system_prompt})
    elif req.prompt and req.prompt.strip():
        if req.system_prompt:
            msgs.append({"role": "system", "content": req.system_prompt})
        msgs.append({"role": "user", "content": req.prompt})
    else:
        raise HTTPException(status_code=400, detail="prompt or messages is required.")

    client = get_openai_client()
    try:
        resp = client.chat.completions.create(
            model=resolved,
            messages=msgs,
            temperature=0.2 if req.temperature is None else req.temperature,
            top_p=0.7 if req.top_p is None else req.top_p,
            max_tokens=1024 if req.max_tokens is None else req.max_tokens,
            stream=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reply = resp.choices[0].message.content or "" if resp.choices else ""
    return {"model": resolved, "reply": reply}


@app.post("/v1/chat/completions", response_model=None)
def openai_chat_completions(req: OpenAIChatRequest) -> Any:
    resolved = resolve_model(req.model)
    raw_messages = [m.model_dump() for m in req.messages]
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    client = get_openai_client()

    if req.stream:
        def event_stream() -> Iterator[str]:
            try:
                stream = client.chat.completions.create(
                    model=resolved,
                    messages=raw_messages,
                    temperature=0.2 if req.temperature is None else req.temperature,
                    top_p=0.7 if req.top_p is None else req.top_p,
                    max_tokens=1024 if req.max_tokens is None else req.max_tokens,
                    stream=True,
                )
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = getattr(chunk.choices[0].delta, "content", None)
                    if delta:
                        payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resolved,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                done = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resolved,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        resp = client.chat.completions.create(
            model=resolved,
            messages=raw_messages,
            temperature=0.2 if req.temperature is None else req.temperature,
            top_p=0.7 if req.top_p is None else req.top_p,
            max_tokens=1024 if req.max_tokens is None else req.max_tokens,
            stream=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    reply = resp.choices[0].message.content or "" if resp.choices else ""
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": resolved,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
    }
