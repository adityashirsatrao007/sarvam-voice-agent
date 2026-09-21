import io
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from configs.settings import settings
from src.agent.voice_agent import VoiceAgent
from src.api.metrics import (
    ACTIVE_SESSIONS,
    REQUEST_COUNT,
    STT_LATENCY,
    TOOL_CALL_COUNT,
    TOTAL_LATENCY,
    TTS_LATENCY,
)
from src.tools.builtin_tools import register_builtin_tools

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    register_builtin_tools()
    app.state.agent = VoiceAgent()
    app.state.start_time = time.time()
    logger.info("server.started")
    yield
    logger.info("server.stopped")


app = FastAPI(
    title="Sarvam Voice Agent",
    description="Multilingual voice agent powered by Sarvam AI",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id

    response = await call_next(request)

    response.headers["X-Request-ID"] = request_id
    return response


async def verify_auth(request: Request):
    if not settings.has_auth():
        return

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or auth[7:] != settings.auth_token:
        raise HTTPException(status_code=401, detail="Unauthorized")


class TextRequest(BaseModel):
    text: str
    language: str | None = None


class TextResponseModel(BaseModel):
    text: str
    language: str
    tool_calls: list[str]
    metrics: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float


@app.get("/health", response_model=HealthResponse)
async def health():
    uptime = time.time() - app.state.start_time
    return HealthResponse(status="healthy", version="0.1.0", uptime_seconds=uptime)


@app.post("/voice", response_class=StreamingResponse)
async def process_voice(
    file: UploadFile = File(...),  # noqa: B008
    _auth: None = Depends(verify_auth),
) -> StreamingResponse:
    agent: VoiceAgent = app.state.agent
    ACTIVE_SESSIONS.inc()

    try:
        audio_bytes = await file.read()

        if len(audio_bytes) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="File too large")
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio file")

        response = await agent.process_voice_input(audio_bytes)

        total_s = response.metrics.get("total_latency_ms", 0) / 1000
        TOTAL_LATENCY.observe(total_s)
        STT_LATENCY.observe(response.metrics.get("stt_latency_ms", 0) / 1000)
        TTS_LATENCY.observe(response.metrics.get("tts_latency_ms", 0) / 1000)
        REQUEST_COUNT.labels(status="success", language=response.language).inc()

        for tool in response.tool_calls_used:
            TOOL_CALL_COUNT.labels(tool_name=tool, status="success").inc()

        return StreamingResponse(
            io.BytesIO(response.audio_bytes),
            media_type="audio/wav",
            headers={
                "X-Transcript": response.text,
                "X-Language": response.language,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        REQUEST_COUNT.labels(status="error", language="unknown").inc()
        logger.error("voice.error", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error") from e
    finally:
        ACTIVE_SESSIONS.inc(-1)


@app.post("/text", response_model=TextResponseModel)
async def process_text(
    request: TextRequest,
    _auth: None = Depends(verify_auth),
) -> TextResponseModel:
    agent: VoiceAgent = app.state.agent

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    try:
        response = await agent.process_text_input(request.text)

        return TextResponseModel(
            text=response.text,
            language=request.language or "hi-IN",
            tool_calls=response.tool_calls_used,
            metrics=response.metrics,
        )
    except Exception as e:
        REQUEST_COUNT.labels(status="error", language="unknown").inc()
        logger.error("text.error", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error") from e


@app.post("/reset")
async def reset_session(_auth: None = Depends(verify_auth)):
    app.state.agent.reset()
    return {"status": "reset"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
