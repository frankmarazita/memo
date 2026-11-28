"""Decode uploaded audio to mono float32 PCM, and encode PCM into the
container formats clients ask for."""

from __future__ import annotations

import io
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf

FFMPEG_RATE = 16_000
FFMPEG_TIMEOUT_S = 120


class AudioDecodeError(ValueError):
    pass


def decode(data: bytes, suffix: str = "") -> tuple[np.ndarray, int]:
    """Decode any audio file to (mono float32 PCM, sample_rate).

    libsndfile handles wav/flac/ogg/mp3 in-process; anything else (m4a, webm,
    aac, ...) goes through ffmpeg. ffmpeg reads from a temp file rather than a
    pipe because MP4/M4A often put the index at the end and need seeking.
    """
    try:
        pcm, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (RuntimeError, TypeError):
        return _ffmpeg_decode(data, suffix), FFMPEG_RATE
    return pcm.mean(axis=1), rate


def _ffmpeg_decode(data: bytes, suffix: str) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(data)
        tmp.flush()
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", tmp.name, "-vn", "-ac", "1", "-ar", str(FFMPEG_RATE), "-f", "f32le", "pipe:1",
        ]  # fmt: skip
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_S)
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            raise AudioDecodeError(f"ffmpeg failed: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError(proc.stderr.decode(errors="replace").strip() or "no audio decoded")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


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
