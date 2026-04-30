# Cloud-to-Edge LangGraph + OpenVINO (Implementation)

This project demonstrates a local inference endpoint backed by an existing framework (**OpenVINO GenAI**) and consumed by a **LangGraph** workflow hosted in **FastAPI**.

## Part A - Engine Selection & Optimization

### Engine choice
- **Framework**: OpenVINO GenAI (`LLMPipeline`) for local inference.
- **Why**: It supports device routing with `AUTO:NPU,GPU,CPU`, giving direct control over hardware prioritization and fallback.

### Quantization strategy
- **Method**: INT4 symmetric weight compression (`nncf.compress_weights(... INT4_SYM)`).
- **Target model class**: 3B-8B instruct models (tested flow with 3B family).
- **Why INT4**:
  - Fits the model weights inside a 3.5GB memory envelope more reliably than FP16/INT8.
  - Preserves instruction-following and tool-calling behavior better than ultra-aggressive mixed bit-width settings for this size class.
- **How to run**:
  1. `python scripts/quantize_openvino.py --model-id Qwen/Qwen2.5-3B-Instruct --output-dir ./models/qwen2.5-3b-instruct-int4`
  2. Set `LOCAL_MODEL_PATH=./models/qwen2.5-3b-instruct-int4`

### KV cache tuning / memory control
Memory pressure is controlled using two hard gates:
1. `MAX_CONTEXT_TOKENS` (default 2048): the LangGraph `trim_context` node clips old turns before inference to prevent unbounded KV growth.
2. `MAX_CONCURRENT_SESSIONS` (default 2): a semaphore in `LocalEngine` caps simultaneous generations.

Result: long conversations remain bounded because old context is trimmed before each call, and parallel requests cannot oversubscribe runtime memory.

## Part B - Agentic Bridge (1-page architectural brief)

### Integration shape
- FastAPI is the northbound API.
- LangGraph orchestrates nodes (`trim_context` -> `local_infer`).
- `local_infer` calls a dedicated local endpoint (`POST /engine/infer`) through a shared async HTTP client.
- `/engine/infer` is the bridge into the OpenVINO engine wrapper (`LocalEngine`).

### Latency orchestration
- Reused `httpx.AsyncClient` with keep-alive pooling minimizes connection setup overhead for each graph node call.
- Loopback-only local endpoint avoids internet RTT and keeps p50 route latency stable for multi-step graphs.
- Blocking generation runs in `run_in_executor` so FastAPI remains responsive while inference streams tokens.
- Single shared model instance avoids per-request model reload.

### Interrupt handling (hard interrupt)
- `POST /interrupt` and `interrupt_previous=true` in `/chat` both trigger cancellation.
- Implementation detail:
  - Cancel active asyncio task for the session.
  - Set a per-session `Event` checked by the generation streamer callback.
  - Streamer returns `False` immediately on interrupt, stopping generation and releasing buffers.
- Outcome: when a new request arrives mid-generation, previous decoding halts quickly and does not continue burning CPU/NPU/GPU cycles.

### Hardware fallback / thermal resilience
- Engine device is configured as `AUTO:NPU,GPU,CPU` (environment variable `OV_DEVICE`).
- OpenVINO runtime prioritizes NPU first, then routes to GPU/CPU if NPU cannot satisfy execution constraints (including transient performance/availability issues such as thermal throttling).
- Operationally, this is exposed as config-only behavior, so deployments can tune fallback policy without code changes.

## Part C - Integration Proof (Python/FastAPI)

### What is included
- `app/main.py`: FastAPI server with `/chat`, `/interrupt`, `/health`.
- `app/main.py`: also exposes `/engine/infer` (local inference endpoint for graph nodes).
- `app/workflow.py`: LangGraph workflow with custom local-engine node.
- `app/local_engine.py`: optimized local inference wrapper + interrupt flags + concurrency controls.
- `scripts/benchmark.py`: outputs TTFT, tokens/sec, and peak RSS memory.

### Run
1. Install deps:
   - `pip install -e .`
   - `pip install -e .[openvino]`
2. Configure:
   - `set LOCAL_MODEL_PATH=./models/qwen2.5-3b-instruct-int4`
   - `set OV_DEVICE=AUTO:NPU,GPU,CPU`
   - `set MAX_CONTEXT_TOKENS=2048`
3. Start API:
   - `uvicorn app.main:app --host 0.0.0.0 --port 8000`
4. Benchmark:
   - `python scripts/benchmark.py --base-url http://127.0.0.1:8000 --rounds 5`

### Example API call
`POST /chat`
```json
{
  "session_id": "user-123",
  "user_message": "Decide which tool to call first to debug a failed deploy.",
  "interrupt_previous": true
}
```
