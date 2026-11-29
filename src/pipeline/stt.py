import asyncio
from dataclasses import dataclass

import structlog
from sarvamai import SarvamAI

from configs.settings import settings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class STTResult:
    text: str
    detected_language: str
    confidence: float | None


class SpeechToText:

    def __init__(self, client: SarvamAI | None = None) -> None:
        self._client = client or SarvamAI(api_subscription_key=settings.require_api_key())
        self._model = settings.stt_model

    def _convert_sync(self, audio_bytes: bytes, kwargs: dict) -> STTResult:
        response = self._client.speech_to_text.convert(
            audio=audio_bytes, model=self._model, **kwargs
        )
        return STTResult(
            text=response.transcript,
            detected_language=response.language_code,
            confidence=getattr(response, "confidence", None),
        )

    async def transcribe(
        self,
        audio_bytes: bytes,
        language_code: str | None = None,
        mode: str = "transcribe",
    ) -> STTResult:
        if not audio_bytes:
            raise ValueError("Audio bytes cannot be empty")

        logger.info("stt.transcribe", mode=mode, lang=language_code)

        kwargs: dict = {"mode": mode}
        if language_code:
            kwargs["language_code"] = language_code

        try:
            return await asyncio.to_thread(self._convert_sync, audio_bytes, kwargs)
        except ValueError:
            raise
        except Exception as e:
            raise RuntimeError(f"STT failed: {e}") from e

    async def translate_to_english(self, audio_bytes: bytes) -> STTResult:
        return await self.transcribe(audio_bytes, mode="translate")

    async def transliterate(
        self, audio_bytes: bytes, target_script: str = "devanagari"
    ) -> STTResult:
        return await self.transcribe(audio_bytes, mode="translit")
