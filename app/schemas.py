from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Client session for interrupt tracking")
    user_message: str
    interrupt_previous: bool = True


class ChatResponse(BaseModel):
    session_id: str
    output: str
    ttft_ms: float
    total_tokens: int
    tokens_per_second: float
    device_used: str


class InterruptRequest(BaseModel):
    session_id: str
    reason: Optional[str] = "user_cancelled"


class InterruptResponse(BaseModel):
    session_id: str
    interrupted: bool


class EngineInferRequest(BaseModel):
    session_id: str
    prompt: str


class EngineInferResponse(BaseModel):
    output: str
    ttft_ms: float
    total_tokens: int
    tokens_per_second: float
    device_used: str
