import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import structlog
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from configs.settings import settings

logger = structlog.get_logger(__name__)

SARVAM_BASE_URL = "https://api.sarvam.ai/v1"


class LLMError(Exception):
    pass


class ToolCall:
    __slots__ = ("id", "name", "arguments")

    def __init__(self, id: str, name: str, arguments: dict[str, Any]) -> None:  # noqa: A002
        self.id = id
        self.name = name
        self.arguments = arguments

    def __repr__(self) -> str:
        return f"ToolCall(id={self.id!r}, name={self.name!r})"


class LLMResponse:
    __slots__ = ("content", "tool_calls", "finish_reason", "usage")

    def __init__(
        self,
        content: str,
        tool_calls: list[ToolCall] | None,
        finish_reason: str | None,
        usage: dict[str, int],
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls
        self.finish_reason = finish_reason
        self.usage = usage


class LLMEngine:

    def __init__(self, client: AsyncOpenAI | None = None) -> None:
        self._client = client or AsyncOpenAI(
            api_key=settings.require_api_key(),
            base_url=SARVAM_BASE_URL,
            timeout=settings.request_timeout_seconds,
            max_retries=0,
        )
        self._model = settings.llm_model

    async def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature or settings.temperature,
            "max_tokens": max_tokens or settings.max_llm_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        logger.info("llm.generate", model=self._model, n_messages=len(messages))

        last_error: Exception | None = None
        for attempt in range(settings.max_retry_attempts):
            try:
                response = await self._client.chat.completions.create(**kwargs)
                return self._parse_response(response)
            except AuthenticationError as e:
                raise LLMError(f"Auth failed: {e}") from e
            except RateLimitError as e:
                last_error = e
                delay = settings.retry_base_delay * (2 ** attempt)
                logger.warning("llm.rate_limited", attempt=attempt + 1, retry_after=delay)
                await asyncio.sleep(delay)
            except (APIConnectionError, APITimeoutError) as e:
                last_error = e
                delay = settings.retry_base_delay * (2 ** attempt)
                logger.warning("llm.connection_error", attempt=attempt + 1, error=type(e).__name__)
                await asyncio.sleep(delay)
            except Exception as e:
                raise LLMError(f"LLM failed: {e}") from e

        raise LLMError(f"Exhausted retries ({settings.max_retry_attempts}): {last_error}")

    async def generate_streaming(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[str, None]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": settings.temperature,
            "max_tokens": settings.max_llm_tokens,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        stream = await self._client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def _parse_response(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message

        tool_calls = None
        if message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        if response.usage:
            usage["prompt_tokens"] = response.usage.prompt_tokens or 0
            usage["completion_tokens"] = response.usage.completion_tokens or 0

        return LLMResponse(
            content=message.content or "",
            tool_calls=tool_calls or None,
            finish_reason=choice.finish_reason,
            usage=usage,
        )

    def build_system_prompt(self, agent_name: str = "Sarvam Voice Agent") -> str:
        return (
            f"You are {agent_name}, a helpful multilingual voice assistant for India. "
            "You speak naturally in the language the user speaks. "
            "You can use tools when needed to fetch real data or perform actions. "
            "Keep responses concise and voice-friendly (under 3 sentences unless asked). "
            "If the user mixes languages, respond in the same style."
        )
