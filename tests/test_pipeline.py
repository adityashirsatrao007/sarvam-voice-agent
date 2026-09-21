from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent.memory import ConversationMemory
from src.agent.voice_agent import TextResponse
from src.evals.harness import EvalCase, EvalHarness
from src.pipeline.llm import LLMEngine
from src.pipeline.stt import SpeechToText
from src.tools.builtin_tools import calculate, get_current_time
from src.tools.registry import ToolRegistry


class TestConversationMemory:
    def test_add_messages(self):
        mem = ConversationMemory(system_prompt="test")
        mem.add_user_message("Hello")
        mem.add_assistant_message("Hi")
        assert mem.turn_count == 2

    def test_sliding_window(self):
        mem = ConversationMemory(system_prompt="sys", max_turns=3)
        for i in range(10):
            mem.add_user_message(f"msg {i}")
            mem.add_assistant_message(f"reply {i}")
        assert len(mem.to_messages()) <= 7

    def test_tool_call_messages(self):
        mem = ConversationMemory(system_prompt="sys")
        mem.add_user_message("What time?")
        mem.add_tool_call("tc-1", "get_current_time", {"timezone": "IST"})
        mem.add_tool_result("tc-1", "get_current_time", '{"time": "10:30"}')
        mem.add_assistant_message("It's 10:30.")

        msgs = mem.to_messages()
        assert len(msgs) == 5
        assert "tool_calls" in msgs[2]
        assert msgs[3]["role"] == "tool"

    def test_clear(self):
        mem = ConversationMemory(system_prompt="sys")
        mem.add_user_message("Hi")
        mem.clear()
        assert mem.turn_count == 0


class TestToolRegistry:
    def test_register_and_execute(self):
        reg = ToolRegistry()

        async def add(a: int, b: int) -> int:
            return a + b

        reg.register("add", "Add", {}, add)
        assert reg.get("add") is not None

    @pytest.mark.asyncio
    async def test_execute(self):
        reg = ToolRegistry()

        async def add(a: int, b: int) -> int:
            return a + b

        reg.register("add", "Add", {}, add)
        assert await reg.execute("add", {"a": 3, "b": 4}) == 7

    @pytest.mark.asyncio
    async def test_unknown_tool(self):
        reg = ToolRegistry()
        result = await reg.execute("nope", {})
        assert "error" in result

    @pytest.mark.asyncio
    async def test_tool_error_isolation(self):
        reg = ToolRegistry()

        async def boom():
            raise RuntimeError("kaboom")

        reg.register("boom", "Explodes", {}, boom)
        result = await reg.execute("boom", {})
        assert "error" in result


class TestBuiltinTools:
    @pytest.mark.asyncio
    async def test_time(self):
        result = await get_current_time()
        assert "time" in result
        assert "date" in result

    @pytest.mark.asyncio
    async def test_calculate(self):
        result = await calculate("2 + 3")
        assert result["result"] == 5.0

    @pytest.mark.asyncio
    async def test_calculate_bad_input(self):
        result = await calculate("import os")
        assert "error" in result


class TestSTT:
    @pytest.mark.asyncio
    async def test_transcribe(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.transcript = "Namaste"
        mock_response.language_code = "hi-IN"
        mock_response.confidence = 0.95
        mock_client.speech_to_text.convert.return_value = mock_response

        stt = SpeechToText(client=mock_client)
        result = await stt.transcribe(b"fake audio")
        assert result.text == "Namaste"

    @pytest.mark.asyncio
    async def test_empty_audio(self):
        with pytest.raises(ValueError):
            await SpeechToText(client=MagicMock()).transcribe(b"")


class TestLLM:
    @pytest.mark.asyncio
    async def test_generate(self):
        mock_client = AsyncMock()
        mock_choice = MagicMock()
        mock_message = MagicMock()
        mock_message.content = "Hello"
        mock_message.tool_calls = None
        mock_choice.message = mock_message
        mock_choice.finish_reason = "stop"

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 50
        mock_usage.completion_tokens = 20

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = mock_usage
        mock_client.chat.completions.create.return_value = mock_response

        llm = LLMEngine(client=mock_client)
        result = await llm.generate([{"role": "user", "content": "Hi"}])
        assert result.content == "Hello"
        assert result.usage["prompt_tokens"] == 50


class TestEvalHarness:
    @pytest.mark.asyncio
    async def test_run(self):
        mock_agent = AsyncMock()
        mock_agent.process_text_input.return_value = TextResponse(
            text="10:30 AM", tool_calls_used=["get_current_time"], metrics={}
        )

        harness = EvalHarness(mock_agent)
        cases = [
            EvalCase(id="t1", input_text="time?", expected_behavior="tool_call",
                     expected_tool="get_current_time")
        ]
        report = await harness.run_all(cases)
        assert report.passed == 1
