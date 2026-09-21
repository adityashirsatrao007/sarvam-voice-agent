from prometheus_client import Counter, Histogram

STT_LATENCY = Histogram(
    "voice_agent_stt_latency_seconds",
    "STT latency",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

LLM_LATENCY = Histogram(
    "voice_agent_llm_latency_seconds",
    "LLM latency",
    buckets=[0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)

TTS_LATENCY = Histogram(
    "voice_agent_tts_latency_seconds",
    "TTS latency",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

TOTAL_LATENCY = Histogram(
    "voice_agent_total_latency_seconds",
    "End-to-end latency",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 15.0],
)

REQUEST_COUNT = Counter(
    "voice_agent_requests_total",
    "Total requests",
    ["status", "language"],
)

TOOL_CALL_COUNT = Counter(
    "voice_agent_tool_calls_total",
    "Tool invocations",
    ["tool_name", "status"],
)

ACTIVE_SESSIONS = Counter(
    "voice_agent_active_sessions",
    "Active sessions",
)
