import json
from dataclasses import dataclass
from typing import Any

from configs.settings import settings


@dataclass
class Turn:
    role: str
    content: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_arguments: dict[str, Any] | None = None


class ConversationMemory:

    def __init__(self, system_prompt: str, max_turns: int | None = None) -> None:
        self._system_prompt = system_prompt
        self._max_turns = max_turns or settings.max_context_turns
        self._turns: list[Turn] = []

    def add_user_message(self, content: str) -> None:
        self._turns.append(Turn(role="user", content=content))

    def add_assistant_message(self, content: str) -> None:
        self._turns.append(Turn(role="assistant", content=content))

    def add_tool_call(self, tool_call_id: str, tool_name: str, arguments: dict) -> None:
        self._turns.append(
            Turn(role="assistant", content="", tool_call_id=tool_call_id,
                 tool_name=tool_name, tool_arguments=arguments)
        )

    def add_tool_result(self, tool_call_id: str, tool_name: str, result: str) -> None:
        self._turns.append(
            Turn(role="tool", content=result, tool_call_id=tool_call_id, tool_name=tool_name)
        )

    def to_messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt}]

        recent = self._turns[-self._max_turns * 2:]

        i = 0
        while i < len(recent):
            turn = recent[i]

            if turn.role == "tool":
                tool_results = []
                while i < len(recent) and recent[i].role == "tool":
                    tool_results.append(recent[i])
                    i += 1
                for tr in tool_results:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tr.tool_call_id or "",
                        "content": tr.content,
                    })
                continue

            if turn.role == "assistant" and turn.tool_call_id:
                args_json = json.dumps(turn.tool_arguments or {}, ensure_ascii=False, default=str)
                messages.append({
                    "role": "assistant",
                    "content": turn.content or None,
                    "tool_calls": [{
                        "id": turn.tool_call_id,
                        "type": "function",
                        "function": {"name": turn.tool_name or "", "arguments": args_json},
                    }],
                })
            else:
                messages.append({"role": turn.role, "content": turn.content})

            i += 1

        return messages

    def clear(self) -> None:
        self._turns.clear()

    def get_last_user_message(self) -> str | None:
        for turn in reversed(self._turns):
            if turn.role == "user":
                return turn.content
        return None

    @property
    def turn_count(self) -> int:
        return len([t for t in self._turns if t.role in ("user", "assistant")])
