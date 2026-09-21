from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "SARVAM_", "env_file": ".env"}

    api_key: str = Field(..., min_length=1)

    stt_model: str = "saaras:v3"
    llm_model: str = "sarvam-105b"
    tts_model: str = "bulbul:v3"
    tts_speaker: str = "anushka"

    max_context_turns: int = 20
    max_llm_tokens: int = 1024
    temperature: float = 0.3
    max_tool_rounds: int = 5

    request_timeout_seconds: float = 30.0
    max_retry_attempts: int = 3
    retry_base_delay: float = 0.5
    max_upload_bytes: int = 10 * 1024 * 1024

    auth_token: str = ""

    eval_dataset_path: str = "data/eval_datasets/default.jsonl"
    prometheus_port: int = 9090

    def has_auth(self) -> bool:
        return bool(self.auth_token)


settings = Settings()
