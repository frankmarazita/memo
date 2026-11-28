# memo

A self-hosted voice server. Two independent capabilities exposed over the network:

- **Speech-to-text** — transcribe audio to text, including live as it's spoken (NVIDIA Nemotron
  Speech Streaming 0.6B on NeMo-Speech.cpp).
- **Text-to-speech** — synthesize audio from text (Kyutai Pocket TTS).

STT and TTS are deliberately separate flows so each can be used on its own, and a
higher-level voice-agent layer can be composed on top later.

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/stt` | Upload an audio file → transcript JSON |
| `WS`   | `/stt/live` | Stream PCM16 at 16 kHz → transcript pushed as you speak; `done` → final |
| `WS`   | `/stt/stream` | Stream PCM frames, send `partial`/`done` → transcript |
| `POST` | `/tts` | `{text, voice?}` → WAV audio |
| `WS`   | `/tts/stream` | Send `{text, voice?}` → binary PCM chunks |
| `GET`  | `/health` | Liveness check |

### Standard protocols

memo also speaks two common protocols so existing clients work without custom code:

- **OpenAI audio API** — point an OpenAI SDK or tool at `http://<host>:8000/v1`.
  - `POST /v1/audio/transcriptions` (`response_format`: `json`, `text`, `verbose_json`)
  - `POST /v1/audio/speech` (`response_format`: `mp3`, `opus`, `flac`, `wav`, `pcm`). OpenAI voice
    names use the default voice; Pocket TTS voice names (e.g. `marius`) select that voice.
  - `GET /v1/models`
  - The `model` field is accepted but ignored.
- **Wyoming** (Home Assistant Assist) — TCP on port `10300`. Add it in Home Assistant with the
  Wyoming Protocol integration and pick memo as the speech-to-text and text-to-speech engine.

## Running

STT runs on the GPU (Metal on Apple Silicon, CUDA on Linux) or CPU; its engine and model download on
first start. TTS runs on CPU.

```sh
# Local (dev)
uv sync
uv run uvicorn app.main:app --reload

# Container (GPU)
docker compose up --build
```

Configuration is via `MEMO_*` environment variables — e.g. `MEMO_STT_DEVICE=cpu` to keep STT off
the GPU, `MEMO_TTS_DEVICE=cpu`. Models load in the background at startup; `/health` reports whether each
is ready. Set `MEMO_LAZY_LOAD=true` to load them on first request instead. The Wyoming server
listens on `MEMO_WYOMING_HOST`/`MEMO_WYOMING_PORT` (default `0.0.0.0:10300`; set the port to `0` to disable it).
