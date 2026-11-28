# memo

A self-hosted voice server. Two independent capabilities exposed over the network:

- **Speech-to-text** — transcribe audio to text, including live as it's spoken (NVIDIA Nemotron
  Speech Streaming 0.6B on NeMo-Speech.cpp).
- **Text-to-speech** — synthesize audio from text, with a choice of engine: Kyutai Pocket TTS or
  NVIDIA MagpieTTS.

STT and TTS are deliberately separate flows so each can be used on its own, and a
higher-level voice-agent layer can be composed on top later.

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/stt` | Upload an audio file → transcript JSON |
| `WS`   | `/stt/live` | Stream PCM16 (16 kHz, or send `{"sample_rate": N}` first) → transcript pushed as you speak; `done` → final |
| `POST` | `/tts` | `{text, voice?, speed?}` → WAV audio |
| `WS`   | `/tts/stream` | Send `{text, voice?, speed?}` → binary float32 PCM chunks |
| `GET`  | `/health` | Liveness check |

### Standard protocols

memo also speaks two common protocols so existing clients work without custom code:

- **OpenAI audio API** — point an OpenAI SDK or tool at `http://<host>:8000/v1`.
  - `POST /v1/audio/transcriptions` (`response_format`: `json`, `text`, `verbose_json`)
  - `POST /v1/audio/speech` (`response_format`: `mp3`, `opus`, `flac`, `wav`, `pcm`). OpenAI voice
    names use the default voice; the engine's own voice names (e.g. `marius`) select that voice.
  - `GET /v1/models`
  - The `model` field is accepted but ignored.
- **Wyoming** (Home Assistant Assist) — TCP on port `10300`. Add it in Home Assistant with the
  Wyoming Protocol integration and pick memo as the speech-to-text and text-to-speech engine.

## Running

memo is a single binary. The speech engine and models download on first start and are cached
(`~/.cache/memo`, `~/.cache/nemo-speech`, `~/.cache/huggingface`). STT runs on the GPU (Metal on
Apple Silicon, CUDA on Linux) or the CPU; TTS runs on the CPU.

```sh
# Local
cargo run --release

# Container (NVIDIA GPU), or docker-compose.cpu.yml for CPU-only hosts
docker compose up --build
```

`uv run scripts/e2e.py http://localhost:8000 10300` exercises every endpoint against a running
server.

## Configuration

Environment variables:

| Variable | Default | |
|---|---|---|
| `MEMO_HOST`, `MEMO_PORT` | `0.0.0.0`, `8000` | HTTP listener |
| `MEMO_WYOMING_HOST`, `MEMO_WYOMING_PORT` | `0.0.0.0`, `10300` | Wyoming listener; port `0` disables it |
| `MEMO_STT_DEVICE` | `gpu` | `gpu` or `cpu`; falls back to CPU when no GPU is available |
| `MEMO_STT_MODEL` | `nvidia/nemotron-speech-streaming-en-0.6b` | Streaming speech-to-text model |
| `MEMO_STT_RIGHT_CONTEXT` | `1` | Live chunk size in 80 ms frames: `0` 80 ms, `1` 160 ms, `6` 560 ms, `13` 1.12 s |
| `MEMO_STT_MAX_SECONDS` | `300` | Longest live transcription stream |
| `MEMO_TTS_ENGINE` | `pocket` | `pocket` (Kyutai Pocket TTS) or `magpie` (NVIDIA MagpieTTS) |
| `MEMO_LAZY_LOAD` | `false` | Load models on first request instead of in the background at startup |

`/health` reports whether each model has loaded. Logging follows `RUST_LOG` (default `info`).

## Desktop dictation

`memo-dictate` types what you say into whichever window has focus, on any Linux desktop. Hold
Right Ctrl to talk and the text is typed when you let go; tap it to dictate live, with words typed
as you speak, and tap again to stop. A tray icon shows while the microphone is on.

It needs membership of the `input` group (to see the hotkey), [dotool](https://sr.ht/~geb/dotool/)
(to type; without it text goes to the clipboard) and PipeWire.

```sh
MEMO_URL=https://memo.example.com crates/dictate/install.sh
```

This installs a systemd user service; settings live in `~/.config/memo/dictate.env`
(`MEMO_URL`, and `MEMO_HOTKEY` as an evdev key code, default `97` for Right Ctrl).

