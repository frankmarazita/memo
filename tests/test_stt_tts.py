import io
import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import audio
from app.config import get_settings
from app.main import app

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _ffmpeg_encode(tmp_path, suffix: str) -> bytes:
    out = tmp_path / f"clip{suffix}"
    sine = "sine=frequency=440:duration=1:sample_rate=48000"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", sine, str(out)],
        check=True,
    )
    return out.read_bytes()


def test_decode_stereo_wav_downmixes():
    buf = io.BytesIO()
    sf.write(buf, np.ones((8000, 2), dtype=np.float32) * 0.5, 8000, format="WAV", subtype="FLOAT")
    pcm, rate = audio.decode(buf.getvalue())
    assert rate == 8000 and pcm.shape == (8000,)
    assert pcm[0] == pytest.approx(0.5)


@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".webm", ".m4a"])
def test_decode_falls_back_to_ffmpeg(tmp_path, suffix):
    pcm, rate = audio.decode(_ffmpeg_encode(tmp_path, suffix), suffix)
    assert rate == audio.FFMPEG_RATE
    assert abs(pcm.size / rate - 1.0) < 0.1


def test_decode_rejects_garbage():
    with pytest.raises(audio.AudioDecodeError):
        audio.decode(b"not audio", ".wav")


@needs_ffmpeg
def test_openai_transcription_accepts_m4a(client, fake_models, tmp_path):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("voice.m4a", _ffmpeg_encode(tmp_path, ".m4a"), "audio/mp4")},
        data={"response_format": "verbose_json"},
    )
    assert r.status_code == 200
    assert r.json()["text"] == "hello world"
    assert r.json()["duration"] == pytest.approx(1.0, abs=0.1)
    assert fake_models["transcribe_pcm"][0][1] == audio.FFMPEG_RATE


def test_stt_upload_rejects_garbage(client):
    r = client.post("/stt", files={"file": ("clip.wav", b"not audio", "audio/wav")})
    assert r.status_code == 400


def test_stt_stream_dedupes_partials(client, fake_models):
    with client.websocket_connect("/stt/stream") as ws:
        ws.send_text(json.dumps({"sample_rate": 16000}))
        ws.send_bytes(np.zeros(1600, dtype=np.float32).tobytes())
        ws.send_text("partial")
        assert ws.receive_json() == {"text": "hello world", "final": False}
        ws.send_text("partial")
        assert ws.receive_json() == {"text": "hello world", "final": False}
        ws.send_bytes(np.zeros(1600, dtype=np.float32).tobytes())
        ws.send_text("done")
        assert ws.receive_json() == {"text": "hello world", "final": True}
    sizes = [(pcm.size, rate) for pcm, rate in fake_models["transcribe_pcm"]]
    assert sizes == [(1600, 16000), (3200, 16000)]


def test_stt_stream_caps_buffer(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "stt_stream_max_seconds", 1)
    with client.websocket_connect("/stt/stream") as ws:
        ws.send_text(json.dumps({"sample_rate": 1000}))
        ws.send_bytes(np.zeros(1001, dtype=np.float32).tobytes())
        assert ws.receive_json() == {"error": "stream too long"}


def test_tts_stream_sends_chunks(client, fake_models):
    with client.websocket_connect("/tts/stream") as ws:
        ws.send_json({"text": "hi", "voice": "alba"})
        assert ws.receive_json() == {"event": "start", "sample_rate": 24_000}
        received = ws.receive_bytes() + ws.receive_bytes()
        assert ws.receive_json() == {"event": "end"}
    assert len(received) == 12_000 * 4
    assert fake_models["synthesize_stream"] == [("hi", "alba", 1.0)]


def test_health_reports_model_state(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models"] == {"stt": False, "tts": False}


def _pcm16(samples: int) -> bytes:
    return np.zeros(samples, dtype="<i2").tobytes()


def test_stt_live_pushes_partials_then_final(client, fake_models):
    with client.websocket_connect("/stt/live") as ws:
        ws.send_bytes(_pcm16(800))
        ws.send_bytes(_pcm16(800))
        assert ws.receive_json() == {"type": "partial", "text": "hello"}
        ws.send_bytes(_pcm16(800))
        ws.send_text("done")
        assert ws.receive_json() == {"type": "final", "text": "hello world"}
    [live] = fake_models["live"]
    assert live.samples == 2400 and live.finished


def test_stt_live_rejects_odd_frames(client):
    with client.websocket_connect("/stt/live") as ws:
        ws.send_bytes(b"\x00")
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1003


def test_stt_live_caps_length(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "stt_stream_max_seconds", 0.1)
    with client.websocket_connect("/stt/live") as ws:
        ws.send_bytes(_pcm16(1601))
        assert ws.receive_json() == {"type": "error", "message": "stream too long"}


def test_stt_live_reports_unsupported_model(client, monkeypatch):
    from app.services import stt

    monkeypatch.setattr(stt, "live_transcriber", lambda: None)
    with client.websocket_connect("/stt/live") as ws:
        assert ws.receive_json()["type"] == "error"
