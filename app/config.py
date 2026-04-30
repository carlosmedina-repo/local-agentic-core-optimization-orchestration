from pydantic import BaseModel
import os


class EngineConfig(BaseModel):
    model_path: str = os.getenv("LOCAL_MODEL_PATH", "./models/qwen2.5-3b-instruct-int4")
    device: str = os.getenv("OV_DEVICE", "AUTO:NPU,GPU,CPU")
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "384"))
    # KV-cache control: limit context window and active sessions.
    max_context_tokens: int = int(os.getenv("MAX_CONTEXT_TOKENS", "2048"))
    max_concurrent_sessions: int = int(os.getenv("MAX_CONCURRENT_SESSIONS", "2"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.2"))


class ServerConfig(BaseModel):
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    request_timeout_s: float = float(os.getenv("REQUEST_TIMEOUT_S", "120"))


engine_config = EngineConfig()
server_config = ServerConfig()
