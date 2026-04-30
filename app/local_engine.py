from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from threading import Event

from app.config import engine_config

try:
    import openvino_genai as ov_genai
except ImportError:  # pragma: no cover
    ov_genai = None


@dataclass
class GenerationMetrics:
    text: str
    ttft_ms: float
    total_tokens: int
    tokens_per_second: float
    device_used: str


class LocalEngine:
    """
    OpenVINO-backed local inference wrapper.
    """

    def __init__(self) -> None:
        if ov_genai is None:
            raise RuntimeError(
                "openvino-genai is required. Install with: pip install .[openvino]"
            )
        self._pipeline = ov_genai.LLMPipeline(
            engine_config.model_path,
            device=engine_config.device,
        )
        self._semaphore = asyncio.Semaphore(engine_config.max_concurrent_sessions)
        self._active_interrupts: dict[str, Event] = {}

    def interrupt_session(self, session_id: str) -> bool:
        flag = self._active_interrupts.get(session_id)
        if not flag:
            return False
        flag.set()
        return True

    async def generate(self, *, session_id: str, prompt: str) -> GenerationMetrics:
        async with self._semaphore:
            interrupt_flag = Event()
            self._active_interrupts[session_id] = interrupt_flag
            loop = asyncio.get_running_loop()

            started = time.perf_counter()
            first_token_at: float | None = None
            token_count = 0
            output_parts: list[str] = []

            def streamer(token: str) -> bool:
                nonlocal first_token_at, token_count
                if interrupt_flag.is_set():
                    return False
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                token_count += 1
                output_parts.append(token)
                return True

            generation_config = ov_genai.GenerationConfig(
                max_new_tokens=engine_config.max_new_tokens,
                temperature=engine_config.temperature,
                do_sample=True,
            )

            def _blocking_infer() -> None:
                self._pipeline.generate(
                    prompt,
                    generation_config=generation_config,
                    streamer=streamer,
                )

            try:
                await loop.run_in_executor(None, _blocking_infer)
            finally:
                self._active_interrupts.pop(session_id, None)

            ended = time.perf_counter()
            ttft_ms = ((first_token_at or ended) - started) * 1000
            elapsed = max(ended - (first_token_at or started), 1e-6)
            tps = token_count / elapsed

            return GenerationMetrics(
                text="".join(output_parts),
                ttft_ms=ttft_ms,
                total_tokens=token_count,
                tokens_per_second=tps,
                device_used=engine_config.device,
            )
