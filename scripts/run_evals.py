import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.agent.voice_agent import VoiceAgent
from src.evals.harness import EvalHarness


def main() -> None:
    agent = VoiceAgent()
    harness = EvalHarness(agent)

    eval_path = Path("data/eval_datasets/default.jsonl")
    if not eval_path.exists():
        print(f"Not found: {eval_path}")
        sys.exit(1)

    cases = harness.load_cases(eval_path)
    report = asyncio.run(harness.run_all(cases))

    print(report.summary())

    if report.failures():
        print("\nFailures:")
        for f in report.failures():
            print(f"  [{f.case_id}] {f.details}")

    sys.exit(report.failed > 0)


if __name__ == "__main__":
    main()
