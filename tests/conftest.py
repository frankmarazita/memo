import os

import numpy as np
import pytest

os.environ["MEMO_WYOMING_PORT"] = "0"
os.environ["MEMO_LAZY_LOAD"] = "true"

from app.config import get_settings  # noqa: E402
from app.services import stt, tts  # noqa: E402

get_settings.cache_clear()

FAKE_RATE = 24_000


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    calls: dict[str, list] = {
        "transcribe_pcm": [],
        "synthesize_pcm": [],
        "synthesize_stream": [],
        "live": [],
    }

    class FakeLive:
        def __init__(self, sample_rate=16_000):
            self.sample_rate = sample_rate
            self.samples = 0
            self.finished = False
            calls["live"].append(self)

        def feed(self, pcm):
            self.samples += pcm.size
            return "hello" if self.samples >= 1600 else ""

        def finish(self):
            self.finished = True
            return "hello world"

        def close(self):
            pass

    def transcribe_pcm(pcm, sample_rate):
        calls["transcribe_pcm"].append((pcm, sample_rate))
        return "hello world"

    def tone():
        t = np.arange(FAKE_RATE // 2) / FAKE_RATE
        return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def synthesize_pcm(text, voice=None, speed=1.0):
        calls["synthesize_pcm"].append((text, voice, speed))
        return tone()

    def synthesize_stream(text, voice=None, speed=1.0):
        calls["synthesize_stream"].append((text, voice, speed))
        yield from np.array_split(tone(), 2)

    monkeypatch.setattr(stt, "LiveTranscriber", FakeLive)
    monkeypatch.setattr(stt, "transcribe_pcm", transcribe_pcm)
    monkeypatch.setattr(tts, "synthesize_pcm", synthesize_pcm)
    monkeypatch.setattr(tts, "synthesize_stream", synthesize_stream)
    monkeypatch.setattr(tts, "sample_rate", lambda: FAKE_RATE)
    monkeypatch.setattr(tts, "voices", lambda: ["alba", "marius"])
    return calls


@pytest.fixture
def wav_bytes():
    import io

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(16_000, dtype=np.float32), 16_000, format="WAV", subtype="PCM_16")
    return buf.getvalue()
