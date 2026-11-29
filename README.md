# Sarvam Voice Agent

Production-grade multilingual voice agent built on Sarvam AI APIs.

## Architecture

```
Audio In → [Saaras STT] → [Sarvam-105B LLM + Tools] → [Bulbul TTS] → Audio Out
                              ↕
                      Tool Registry
                  (time, weather, calc, KB search)
                              ↕
                    Conversation Memory
                   (sliding window, tool tracking)
```

## Features

- **23-language STT** via Sarvam Saaras v3 (auto-detect or explicit)
- **LLM reasoning** with tool use / function calling (Sarvam-105B)
- **11-language TTS** via Sarvam Bulbul v3
- **Built-in tools**: time, weather, calculator, knowledge base search
- **Conversation memory** with sliding window and tool call tracking
- **Eval harness** for regression testing across languages
- **Prometheus metrics** for production monitoring
- **FastAPI server** with `/voice`, `/text`, and `/health` endpoints
- **Docker-ready** with docker-compose for full stack

## Quick Start

```bash
cp .env.example .env
# Set your Sarvam API key in .env

pip install -e ".[dev]"
uvicorn src.api.server:app --reload
```

### Text endpoint (no audio)
```bash
curl -X POST http://localhost:8000/text \
  -H "Content-Type: application/json" \
  -d '{"text": "What time is it in Delhi?"}'
```

### Voice endpoint
```bash
curl -X POST http://localhost:8000/voice \
  -F "file=@audio_sample.wav"
```

## Running Evaluations

```bash
pip install -e ".[eval]"
python scripts/run_evals.py
```

## Running Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q      # 15 tests, no API key needed (clients are mocked)
python -m ruff check .
```

CI runs the same commands on Linux and Windows. Importing the package does not
require `SARVAM_API_KEY`: the key is checked when an API client is built, so
tests and docs builds work without secrets.

## Docker

```bash
docker compose up --build
```

## Project Structure

```
├── configs/
│   └── settings.py          # Pydantic settings
├── src/
│   ├── agent/
│   │   ├── voice_agent.py   # Core orchestrator
│   │   └── memory.py        # Conversation memory
│   ├── pipeline/
│   │   ├── stt.py           # Saaras Speech-to-Text
│   │   ├── llm.py           # Sarvam-105B LLM + tool use
│   │   └── tts.py           # Bulbul Text-to-Speech
│   ├── tools/
│   │   ├── registry.py      # Tool registry
│   │   └── builtin_tools.py # Built-in tools
│   ├── evals/
│   │   └── harness.py       # Eval harness
│   └── api/
│       ├── server.py        # FastAPI server
│       └── metrics.py       # Prometheus metrics
├── tests/
│   └── test_pipeline.py     # Unit tests
├── scripts/
│   └── run_evals.py         # Eval runner
├── data/
│   └── eval_datasets/       # Eval test cases
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Skills Demonstrated

- Multilingual NLP (23 Indian languages)
- LLM tool use / function calling
- Voice pipeline (STT → LLM → TTS) with <100ms target
- Production eval harness with regression testing
- Prometheus observability
- FastAPI async server design
- Docker containerization
- Conversation memory with sliding window

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Aditya Shirsatrao.
