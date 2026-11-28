from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMO_", env_file=".env")

    host: str = "0.0.0.0"
    port: int = 8000

    # Device per model so we can run STT on GPU and TTS on CPU.
    stt_device: str = "cuda"  # "cuda" | "cpu"
    tts_device: str = "cpu"

    stt_model: str = "nvidia/nemotron-speech-streaming-en-0.6b"
    # Cache-aware streaming models: [left, right] attention context in 80ms frames.
    # Right context sets the chunk size and latency: 0 -> 80ms, 1 -> 160ms,
    # 6 -> 560ms, 13 -> 1.12s. Ignored for non-streaming models.
    stt_att_context_size: tuple[int, int] = (70, 13)
    # Languages advertised to Wyoming clients.
    stt_languages: list[str] = ["en"]
    # Precision for STT weights on GPU. bf16 ~halves VRAM (~1.2GB) vs fp32,
    # which matters on cards with limited VRAM.
    stt_precision: str = "bfloat16"  # float32 | float16 | bfloat16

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
