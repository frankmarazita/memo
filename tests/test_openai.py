import io

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_models(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["nemotron-speech-streaming-en-0.6b", "pocket-tts"]


@pytest.mark.parametrize("fmt", ["json", "verbose_json"])
def test_transcriptions_json(client, wav_bytes, fmt):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        data={"model": "whisper-1", "response_format": fmt},
    )
    assert r.status_code == 200
    assert r.json()["text"] == "hello world"
    if fmt == "verbose_json":
        assert r.json()["duration"] == pytest.approx(1.0)


def test_transcriptions_text(client, wav_bytes):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        data={"model": "whisper-1", "response_format": "text"},
    )
    assert r.status_code == 200
    assert r.text == "hello world"


def test_transcriptions_rejects_unsupported_format(client, wav_bytes):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        data={"model": "whisper-1", "response_format": "srt"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "response_format"


def test_transcriptions_rejects_undecodable_audio(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", b"not audio", "audio/wav")},
        data={"model": "whisper-1"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "file"


@pytest.mark.parametrize(
    ("fmt", "media_type", "sf_format"),
    [
        ("mp3", "audio/mpeg", "MP3"),
        ("opus", "audio/ogg", "OGG"),
        ("flac", "audio/flac", "FLAC"),
        ("wav", "audio/wav", "WAV"),
    ],
)
def test_speech_formats(client, fmt, media_type, sf_format):
    r = client.post(
        "/v1/audio/speech",
        json={"model": "tts-1", "input": "hi", "voice": "alloy", "response_format": fmt},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == media_type
    assert sf.info(io.BytesIO(r.content)).format == sf_format


def test_speech_pcm_is_raw_int16(client):
    r = client.post("/v1/audio/speech", json={"input": "hi", "response_format": "pcm"})
    assert r.status_code == 200
    assert len(r.content) == 12_000 * 2


def test_speech_defaults_to_mp3(client):
    r = client.post("/v1/audio/speech", json={"input": "hi"})
    assert r.headers["content-type"] == "audio/mpeg"


def test_speech_voice_mapping(client, fake_models):
    client.post("/v1/audio/speech", json={"input": "a", "voice": "nova"})
    client.post("/v1/audio/speech", json={"input": "b", "voice": "marius", "speed": 1.5})
    assert fake_models["synthesize_pcm"] == [("a", None, 1.0), ("b", "marius", 1.5)]


def test_speech_rejects_unknown_voice(client):
    r = client.post("/v1/audio/speech", json={"input": "hi", "voice": "nobody"})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "voice"


def test_speech_rejects_empty_input(client):
    assert client.post("/v1/audio/speech", json={"input": ""}).status_code == 422
