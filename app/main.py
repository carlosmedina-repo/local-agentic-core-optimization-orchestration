from __future__ import annotations

import asyncio
from collections import defaultdict

from fastapi import FastAPI, HTTPException

from app.local_engine import LocalEngine
from app.schemas import (
    ChatRequest,
    ChatResponse,
    EngineInferRequest,
    EngineInferResponse,
    InterruptRequest,
    InterruptResponse,
)
from app.workflow import GraphRunner

app = FastAPI(title="Cloud-to-Edge LangGraph Demo", version="0.1.0")

engine = LocalEngine()
runner = GraphRunner(engine_base_url="http://127.0.0.1:8000")
conversation_store: dict[str, list[str]] = defaultdict(list)
active_tasks: dict[str, asyncio.Task] = {}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/interrupt", response_model=InterruptResponse)
async def interrupt(req: InterruptRequest):
    interrupted = False

    task = active_tasks.get(req.session_id)
    if task and not task.done():
        task.cancel()
        interrupted = True

    engine_interrupted = engine.interrupt_session(req.session_id)
    interrupted = interrupted or engine_interrupted
    return InterruptResponse(session_id=req.session_id, interrupted=interrupted)


@app.post("/engine/infer", response_model=EngineInferResponse)
async def engine_infer(req: EngineInferRequest):
    metrics = await engine.generate(session_id=req.session_id, prompt=req.prompt)
    return EngineInferResponse(
        output=metrics.text,
        ttft_ms=metrics.ttft_ms,
        total_tokens=metrics.total_tokens,
        tokens_per_second=metrics.tokens_per_second,
        device_used=metrics.device_used,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if req.interrupt_previous:
        task = active_tasks.get(req.session_id)
        if task and not task.done():
            task.cancel()
            engine.interrupt_session(req.session_id)

    messages = conversation_store[req.session_id]
    task = asyncio.create_task(
        runner.run(
            session_id=req.session_id,
            user_message=req.user_message,
            messages=messages,
        )
    )
    active_tasks[req.session_id] = task

    try:
        state = await task
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=409, detail="Generation interrupted") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if active_tasks.get(req.session_id) is task:
            active_tasks.pop(req.session_id, None)

    conversation_store[req.session_id] = state["messages"]

    return ChatResponse(
        session_id=req.session_id,
        output=state["output"],
        ttft_ms=state["ttft_ms"],
        total_tokens=state["total_tokens"],
        tokens_per_second=state["tokens_per_second"],
        device_used=state["device_used"],
    )
