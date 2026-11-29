import asyncio
from typing import Any

import structlog
from sarvamai import SarvamAI

from configs.settings import settings

logger = structlog.get_logger(__name__)


class TextToSpeech:

    def __init__(self, client: SarvamAI | None = None) -> None:
        self._client = client or SarvamAI(api_subscription_key=settings.require_api_key())
        self._model = settings.tts_model
        self._default_speaker = settings.tts_speaker

    def _convert_sync(self, text: str, kwargs: dict[str, Any]) -> bytes:
        response = self._client.text_to_speech.convert(**kwargs)
        return response.audio if hasattr(response, "audio") else response

    async def synthesize(
        self,
        text: str,
        language_code: str = "hi-IN",
        speaker: str | None = None,
        pitch: int | None = None,
        pace: float | None = None,
    ) -> bytes:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        logger.info("tts.synthesize", text_length=len(text), lang=language_code)

        kwargs: dict[str, Any] = {
            "text": text,
            "target_language_code": language_code,
            "model": self._model,
            "speaker": speaker or self._default_speaker,
        }
        if pitch is not None:
            kwargs["pitch"] = pitch
        if pace is not None:
            kwargs["pace"] = pace

        try:
            return await asyncio.to_thread(self._convert_sync, text, kwargs)
        except ValueError:
            raise
        except Exception as e:
            raise RuntimeError(f"TTS failed: {e}") from e

    async def synthesize_to_file(
        self, text: str, output_path: str, language_code: str = "hi-IN", speaker: str | None = None
    ) -> str:
        audio_bytes = await self.synthesize(text, language_code, speaker)
        with open(output_path, "wb") as f:
            f.write(audio_bytes)
        return output_path

    @staticmethod
    def detect_language_from_text(text: str) -> str:
        tamil = range(0x0B80, 0x0BFF)
        telugu = range(0x0C00, 0x0C7F)
        bengali = range(0x0980, 0x09FF)
        devanagari = range(0x0900, 0x097F)

        for char in text:
            code = ord(char)
            if code in tamil:
                return "ta-IN"
            if code in telugu:
                return "te-IN"
            if code in bengali:
                return "bn-IN"
            if code in devanagari:
                return "hi-IN"

        return "en-IN"
