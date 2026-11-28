from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMO_", env_file=".env")

    host: str = "0.0.0.0"
    port: int = 8000

    # STT runs on the GPU (Metal on Apple Silicon, CUDA on Linux) unless "cpu".
    stt_device: str = "gpu"  # "gpu" | "cpu"
    tts_device: str = "cpu"

    # Hugging Face repo and GGUF file for the speech engine.
    stt_model: str = "nvidia/nemotron-speech-streaming-en-0.6b"
    stt_model_file: str = "nemotron-speech-streaming-en-0.6b.q8_0.gguf"
    # Streaming look-ahead in 80ms frames; sets chunk size and latency:
    # 0 -> 80ms, 1 -> 160ms, 6 -> 560ms, 13 -> 1.12s.
    stt_right_context: int = 1
    # Where the speech engine runtime is downloaded.
    stt_runtime_dir: str = "~/.cache/memo"
    # Languages advertised to Wyoming clients.
    stt_languages: list[str] = ["en"]

    # False: load models in the background at startup so the first request
    # doesn't pay the load cost. True: load on first request.
    lazy_load: bool = False

    sample_rate: int = 24000

    # Cap on audio buffered by the /stt/stream WebSocket. Each partial
    # re-transcribes the whole buffer, so cost grows with length.
    stt_stream_max_seconds: float = 300

    # Wyoming protocol server (Home Assistant Assist). Port 0 disables it.
    wyoming_host: str = "0.0.0.0"
    wyoming_port: int = 10300


@lru_cache
def get_settings() -> Settings:
    return Settings()
