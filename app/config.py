from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMO_", env_file=".env")

    host: str = "0.0.0.0"
    port: int = 8000

    # Device per model so we can run STT on GPU and TTS on CPU.
    stt_device: str = "cuda"  # "cuda" | "cpu"
    tts_device: str = "cpu"

    stt_model: str = "nvidia/parakeet-tdt-0.6b-v3"
    # Precision for STT weights on GPU. bf16 ~halves VRAM (~1.2GB) vs fp32,
    # which matters on cards with limited VRAM.
    stt_precision: str = "bfloat16"  # float32 | float16 | bfloat16

    # Load models lazily on first request instead of at startup.
    lazy_load: bool = True

    sample_rate: int = 24000

    # Wyoming protocol server (Home Assistant Assist). Port 0 disables it.
    wyoming_host: str = "0.0.0.0"
    wyoming_port: int = 10300


@lru_cache
def get_settings() -> Settings:
    return Settings()
