# memo

A self-hosted voice server. Two independent capabilities exposed over the network:

- **Speech-to-text** — transcribe audio to text (NVIDIA Parakeet TDT 0.6B v3).
- **Text-to-speech** — synthesize audio from text (Kyutai Pocket TTS).

STT and TTS are deliberately separate flows so each can be used on its own, and a
higher-level voice-agent layer can be composed on top later.

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/stt` | Upload an audio file → transcript JSON |
| `WS`   | `/stt/stream` | Stream PCM frames, send `flush`/`done` → transcript |
| `POST` | `/tts` | `{text, voice?}` → WAV audio |
| `WS`   | `/tts/stream` | Send `{text, voice?}` → binary PCM chunks |
| `GET`  | `/health` | Liveness check |

## Running

Requires an NVIDIA GPU for real-time STT. TTS runs on CPU.

```sh
# Local (dev)
uv sync
uv run uvicorn app.main:app --reload

# Container (GPU)
docker compose up --build
```

Configuration is via `MEMO_*` environment variables — e.g. `MEMO_STT_DEVICE=cuda`,
`MEMO_TTS_DEVICE=cpu`.
