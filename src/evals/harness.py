import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class EvalCase:
    id: str
    input_text: str
    expected_behavior: str  # "tool_call" | "direct_answer" | "contains" | "exact_match"
    expected_value: str | None = None
    expected_tool: str | None = None
    language: str = "hi-IN"
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    case_id: str
    passed: bool
    actual_output: str
    expected_output: str | None
    latency_ms: float
    tools_called: list[str]
    details: str = ""


@dataclass
class EvalReport:
    total_cases: int
    passed: int
    failed: int
    pass_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    results: list[EvalResult] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.passed}/{self.total_cases} passed ({self.pass_rate:.1%}) | "
            f"avg {self.avg_latency_ms:.0f}ms p95 {self.p95_latency_ms:.0f}ms"
        )

    def failures(self) -> list[EvalResult]:
        return [r for r in self.results if not r.passed]


class EvalHarness:

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._results: list[EvalResult] = []

    def load_cases(self, path: str | Path) -> list[EvalCase]:
        cases = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    cases.append(EvalCase(**json.loads(line)))
        return cases

    async def run_case(self, case: EvalCase) -> EvalResult:
        start = time.perf_counter()
        response = await self._agent.process_text_input(case.input_text)
        latency_ms = (time.perf_counter() - start) * 1000

        passed = False
        details = ""

        if case.expected_behavior == "tool_call":
            if case.expected_tool:
                passed = case.expected_tool in response.tool_calls_used
            else:
                passed = bool(response.tool_calls_used)
            details = f"Expected tool '{case.expected_tool}', got {response.tool_calls_used}"

        elif case.expected_behavior == "direct_answer":
            passed = len(response.tool_calls_used) == 0

        elif case.expected_behavior == "contains":
            if case.expected_value:
                passed = case.expected_value.lower() in response.text.lower()
            else:
                passed = True

        elif case.expected_behavior == "exact_match":
            passed = response.text.strip() == (case.expected_value or "").strip()

        result = EvalResult(
            case_id=case.id,
            passed=passed,
            actual_output=response.text,
            expected_output=case.expected_value,
            latency_ms=latency_ms,
            tools_called=response.tool_calls_used,
            details=details,
        )

        self._results.append(result)
        return result

    async def run_all(self, cases: list[EvalCase]) -> EvalReport:
        self._results.clear()
        for case in cases:
            await self.run_case(case)
        return self.report()

    def report(self) -> EvalReport:
        total = len(self._results)
        passed = sum(1 for r in self._results if r.passed)

        latencies = [r.latency_ms for r in self._results]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        p95_latency = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0

        return EvalReport(
            total_cases=total,
            passed=passed,
            failed=total - passed,
            pass_rate=passed / total if total > 0 else 0,
            avg_latency_ms=avg_latency,
            p95_latency_ms=p95_latency,
            results=self._results,
        )
