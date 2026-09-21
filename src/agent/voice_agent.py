import json
import time
from dataclasses import dataclass
from typing import Any

import structlog

from src.agent.memory import ConversationMemory
from src.pipeline.llm import LLMEngine, LLMError
from src.pipeline.stt import SpeechToText
from src.pipeline.tts import TextToSpeech
from src.tools.builtin_tools import register_builtin_tools
from src.tools.registry import registry

logger = structlog.get_logger(__name__)


@dataclass
class VoiceResponse:
    text: str
    audio_bytes: bytes
    language: str
    metrics: dict[str, Any]
    tool_calls_used: list[str]


@dataclass
class TextResponse:
    text: str
    tool_calls_used: list[str]
    metrics: dict[str, Any]


class VoiceAgent:

    def __init__(
        self,
        stt: SpeechToText | None = None,
        llm: LLMEngine | None = None,
        tts: TextToSpeech | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self._stt = stt or SpeechToText()
        self._llm = llm or LLMEngine()
        self._tts = tts or TextToSpeech()
        self._max_tool_rounds = 5

        register_builtin_tools()
        prompt = system_prompt or self._llm.build_system_prompt()
        self._memory = ConversationMemory(system_prompt=prompt)

    async def process_voice_input(
        self,
        audio_bytes: bytes,
        output_language: str | None = None,
    ) -> VoiceResponse:
        start = time.perf_counter()
        metrics: dict[str, Any] = {}

        stt_start = time.perf_counter()
        stt_result = await self._stt.transcribe(audio_bytes)
        metrics["stt_latency_ms"] = (time.perf_counter() - stt_start) * 1000
        metrics["detected_language"] = stt_result.detected_language

        text_result = await self.process_text_input(stt_result.text)
        metrics.update(text_result.metrics)

        tts_lang = output_language or stt_result.detected_language
        tts_start = time.perf_counter()
        audio_out = await self._tts.synthesize(text_result.text, language_code=tts_lang)
        metrics["tts_latency_ms"] = (time.perf_counter() - tts_start) * 1000
        metrics["total_latency_ms"] = (time.perf_counter() - start) * 1000

        return VoiceResponse(
            text=text_result.text,
            audio_bytes=audio_out,
            language=tts_lang,
            metrics=metrics,
            tool_calls_used=text_result.tool_calls_used,
        )

    async def process_text_input(self, text: str) -> TextResponse:
        if not text.strip():
            return TextResponse(text="", tool_calls_used=[], metrics={"llm_rounds": 0})

        self._memory.add_user_message(text)

        tools_used: list[str] = []
        rounds = 0

        while rounds < self._max_tool_rounds:
            rounds += 1
            messages = self._memory.to_messages()
            tool_schemas = registry.to_openai_schemas() or None

            try:
                llm_response = await self._llm.generate(messages, tools=tool_schemas)
            except LLMError as e:
                error_text = "I'm having trouble processing that. Please try again."
                self._memory.add_assistant_message(error_text)
                return TextResponse(
                    text=error_text,
                    tool_calls_used=tools_used,
                    metrics={"llm_rounds": rounds, "error": str(e)},
                )

            if not llm_response.tool_calls:
                self._memory.add_assistant_message(llm_response.content)
                return TextResponse(
                    text=llm_response.content,
                    tool_calls_used=tools_used,
                    metrics={
                        "llm_rounds": rounds,
                        "prompt_tokens": llm_response.usage["prompt_tokens"],
                        "completion_tokens": llm_response.usage["completion_tokens"],
                    },
                )

            self._memory.add_assistant_message(llm_response.content or "")

            for tc in llm_response.tool_calls:
                tools_used.append(tc.name)
                self._memory.add_tool_call(tc.id, tc.name, tc.arguments)

                try:
                    result = await registry.execute(tc.name, tc.arguments)
                except Exception as e:
                    result = {"error": f"Tool {tc.name} failed: {e}"}

                result_str = json.dumps(result, ensure_ascii=False, default=str)
                self._memory.add_tool_result(tc.id, tc.name, result_str)

        fallback = "I've processed your request. Let me know if you need anything else."
        self._memory.add_assistant_message(fallback)
        return TextResponse(
            text=fallback, tool_calls_used=tools_used, metrics={"llm_rounds": rounds}
        )

    def reset(self) -> None:
        self._memory.clear()
