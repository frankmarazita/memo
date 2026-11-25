"""Text-to-speech via Kyutai Pocket TTS.

Runs on CPU in real-time. Streams PCM chunks so callers can start
playback at ~first-chunk latency (~200ms) rather than waiting for the
full clip.

Pocket TTS has no native speaking-rate control, so `speed` is applied as
a pitch-preserving time-stretch (librosa phase vocoder) on the generated
audio. speed > 1.0 is faster, < 1.0 is slower.

API surface confirmed against the installed pocket-tts package:
  TTSModel.load_model(language=...) -> model
  model._cached_get_state_for_audio_prompt(voice) -> state  (predefined name or http/https/hf URL)
  model.generate_audio_stream(model_state=state, text_to_generate=text) -> Iterator[Tensor]
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from functools import lru_cache

import numpy as np
import soundfile as sf

from app.config import get_settings

SPEED_MIN, SPEED_MAX = 0.5, 2.0


@lru_cache(maxsize=1)
def _model():
    from pocket_tts import TTSModel

    settings = get_settings()
    model = TTSModel.load_model(language="english")
    model = model.to(settings.tts_device)
    model.eval()
    return model


def sample_rate() -> int:
    return _model().config.mimi.sample_rate


def _resolve_voice(voice: str | None) -> str:
    from pocket_tts.default_parameters import get_default_voice_for_language

    model = _model()
    return voice or get_default_voice_for_language(str(model.origin))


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
    _model()


def _generate(text: str, voice: str | None) -> Iterator[np.ndarray]:
    model = _model()
    state = model._cached_get_state_for_audio_prompt(_resolve_voice(voice))
    for chunk in model.generate_audio_stream(model_state=state, text_to_generate=text):
        yield chunk.detach().to("cpu").float().numpy().reshape(-1)


def synthesize_stream(
    text: str, voice: str | None = None, speed: float = 1.0
) -> Iterator[np.ndarray]:
    """Yield float32 PCM chunks (mono) for the given text.

    At speed == 1.0 this streams chunk-by-chunk for low latency. At other
    speeds the phase vocoder needs the full signal, so it buffers, stretches,
    then emits once.
    """
    speed = _clamp_speed(speed)
    if speed == 1.0:
        yield from _generate(text, voice)
    else:
        chunks = list(_generate(text, voice))
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        yield _speed_adjust(audio, speed)


def synthesize_pcm(text: str, voice: str | None = None, speed: float = 1.0) -> np.ndarray:
    """Synthesize the full clip and return mono float32 PCM at sample_rate()."""
    chunks = list(_generate(text, voice))
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return _speed_adjust(audio, _clamp_speed(speed))


def synthesize_wav(text: str, voice: str | None = None, speed: float = 1.0) -> bytes:
    """Synthesize the full clip and return WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, synthesize_pcm(text, voice, speed), sample_rate(), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def voices() -> list[str]:
    """Names of the built-in Pocket TTS voices."""
    from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES

    return sorted(_ORIGINS_OF_PREDEFINED_VOICES)
