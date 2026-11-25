"""Encode mono float32 PCM into the container formats clients ask for."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class AudioFormat:
    media_type: str
    container: str | None
    subtype: str | None


FORMATS: dict[str, AudioFormat] = {
    "mp3": AudioFormat("audio/mpeg", "MP3", "MPEG_LAYER_III"),
    "opus": AudioFormat("audio/ogg", "OGG", "OPUS"),
    "flac": AudioFormat("audio/flac", "FLAC", "PCM_16"),
    "wav": AudioFormat("audio/wav", "WAV", "PCM_16"),
    "pcm": AudioFormat("audio/pcm", None, None),
}


def to_int16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")


def encode(audio: np.ndarray, sample_rate: int, fmt: str) -> bytes:
    spec = FORMATS[fmt]
    if spec.container is None:
        return to_int16(audio).tobytes()
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format=spec.container, subtype=spec.subtype)
    return buf.getvalue()
