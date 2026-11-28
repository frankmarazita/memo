"""Text-to-speech via Kyutai Pocket TTS.

Runs on CPU in real-time. Streams PCM chunks so callers can start
playback at ~first-chunk latency (~200ms) rather than waiting for the
full clip.

Pocket TTS has no native speaking-rate control, so `speed` is applied as
a pitch-preserving WSOLA time-stretch on the generated audio. speed > 1.0
is faster, < 1.0 is slower.

The model is shared process-wide; generation is serialised with a lock
because concurrent generation on one model instance isn't safe.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from functools import lru_cache

import numpy as np
import soundfile as sf

from app.config import get_settings

SPEED_MIN, SPEED_MAX = 0.5, 2.0

_load_lock = threading.Lock()
_infer_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load():
    from pocket_tts import TTSModel

    settings = get_settings()
    model = TTSModel.load_model(language="english")
    model = model.to(settings.tts_device)
    model.eval()
    return model


def _model():
    with _load_lock:
        return _load()


def is_loaded() -> bool:
    return _load.cache_info().currsize > 0


def sample_rate() -> int:
    return _model().config.mimi.sample_rate


def _resolve_voice(voice: str | None) -> str:
    from pocket_tts.default_parameters import get_default_voice_for_language

    return voice or get_default_voice_for_language(str(_model().origin))


@lru_cache(maxsize=16)
def _voice_state(voice: str) -> dict:
    """Must be called with _infer_lock held."""
    return _model().get_state_for_audio_prompt(voice)


def _clamp_speed(speed: float) -> float:
    return max(SPEED_MIN, min(SPEED_MAX, float(speed)))


def _speed_adjust(audio: np.ndarray, speed: float) -> np.ndarray:
    """Pitch-preserving time-stretch via WSOLA. speed > 1.0 => faster.

    WSOLA (not a phase vocoder) is used because it keeps speech loudness and
    avoids the phasey/echoey artefacts a phase vocoder produces on voice.
    """
    if speed == 1.0 or audio.size == 0:
        return audio
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter

    reader = ArrayReader(audio.astype(np.float32).reshape(1, -1))
    writer = ArrayWriter(1)
    wsola(1, speed=speed).run(reader, writer)
    return writer.data.reshape(-1)


def warmup() -> None:
    """Load the model and precompute the default voice state."""
    voice = _resolve_voice(None)
    with _infer_lock:
        _voice_state(voice)


def _generate(text: str, voice: str | None) -> Iterator[np.ndarray]:
    """Holds the inference lock until exhausted or closed; always close it."""
    model = _model()
    voice = _resolve_voice(voice)
    with _infer_lock:
        state = _voice_state(voice)
        for chunk in model.generate_audio_stream(model_state=state, text_to_generate=text):
            yield chunk.detach().to("cpu").float().numpy().reshape(-1)


def _collect(text: str, voice: str | None) -> np.ndarray:
    gen = _generate(text, voice)
    try:
        chunks = list(gen)
    finally:
        gen.close()
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def synthesize_stream(
    text: str, voice: str | None = None, speed: float = 1.0
) -> Iterator[np.ndarray]:
    """Yield float32 PCM chunks (mono) for the given text.

    At speed == 1.0 this streams chunk-by-chunk for low latency. At other
    speeds WSOLA needs the full signal, so it buffers, stretches, then
    emits once.
    """
    speed = _clamp_speed(speed)
    if speed == 1.0:
        gen = _generate(text, voice)
        try:
            yield from gen
        finally:
            gen.close()
    else:
        yield _speed_adjust(_collect(text, voice), speed)


def synthesize_pcm(text: str, voice: str | None = None, speed: float = 1.0) -> np.ndarray:
    """Synthesize the full clip and return mono float32 PCM at sample_rate()."""
    return _speed_adjust(_collect(text, voice), _clamp_speed(speed))


def synthesize_wav(text: str, voice: str | None = None, speed: float = 1.0) -> bytes:
    """Synthesize the full clip and return WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, synthesize_pcm(text, voice, speed), sample_rate(), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def voices() -> list[str]:
    """Names of the built-in Pocket TTS voices."""
    from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES

    return sorted(_ORIGINS_OF_PREDEFINED_VOICES)
