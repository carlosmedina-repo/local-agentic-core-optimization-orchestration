from __future__ import annotations

from typing import TypedDict, Annotated
import httpx

from langgraph.graph import StateGraph, END

from app.config import engine_config


class AgentState(TypedDict):
    session_id: str
    user_message: str
    messages: Annotated[list[str], "Conversation turns"]
    output: str
    ttft_ms: float
    total_tokens: int
    tokens_per_second: float
    device_used: str


class GraphRunner:
    def __init__(self, engine_base_url: str) -> None:
        self._client = httpx.AsyncClient(
            base_url=engine_base_url,
            timeout=180.0,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        self._graph = self._build()

    def _build(self):
        graph = StateGraph(AgentState)
        graph.add_node("trim_context", self._trim_context_node)
        graph.add_node("local_infer", self._local_infer_node)
        graph.set_entry_point("trim_context")
        graph.add_edge("trim_context", "local_infer")
        graph.add_edge("local_infer", END)
        return graph.compile()

    @staticmethod
    def _rough_token_count(text: str) -> int:
        # Fast approximation for runtime budget enforcement.
        return max(1, len(text) // 4)

    def _trim_context_node(self, state: AgentState) -> AgentState:
        turns = state.get("messages", [])
        turns.append(f"user: {state['user_message']}")

        # Prevent KV cache blowup by trimming old turns to a token budget.
        budget = engine_config.max_context_tokens
        kept: list[str] = []
        running = 0
        for turn in reversed(turns):
            cost = self._rough_token_count(turn)
            if running + cost > budget:
                break
            kept.append(turn)
            running += cost
        kept.reverse()
        state["messages"] = kept
        return state

    async def _local_infer_node(self, state: AgentState) -> AgentState:
        prompt = "\n".join(
            [
                "You are an agentic local assistant. Prefer concise, tool-ready reasoning.",
                *state["messages"],
                "assistant:",
            ]
        )

        res = await self._client.post(
            "/engine/infer",
            json={
                "session_id": state["session_id"],
                "prompt": prompt,
            },
        )
        res.raise_for_status()
        payload = res.json()
        state["output"] = payload["output"]
        state["ttft_ms"] = payload["ttft_ms"]
        state["total_tokens"] = payload["total_tokens"]
        state["tokens_per_second"] = payload["tokens_per_second"]
        state["device_used"] = payload["device_used"]
        state["messages"].append(f"assistant: {payload['output']}")
        return state

    async def run(self, session_id: str, user_message: str, messages: list[str]):
        state: AgentState = {
            "session_id": session_id,
            "user_message": user_message,
            "messages": messages,
            "output": "",
            "ttft_ms": 0.0,
            "total_tokens": 0,
            "tokens_per_second": 0.0,
            "device_used": "",
        }
        return await self._graph.ainvoke(state)
