# memo

A self-hosted voice server: live speech-to-text and natural text-to-speech, in one small binary.

- **Live speech-to-text.** Transcripts stream back as you speak, roughly every 160 ms, and only
  ever grow, so they can be typed out as they arrive. Whole-file transcription too.
- **Text-to-speech** with 26 voices, streamed as it's generated.
- **Works with existing tools:** an OpenAI-compatible audio API, and the Wyoming protocol for
  Home Assistant Assist.
- **Desktop dictation** for Linux: hold a key to talk, or tap it to dictate live into any app.
- **Runs locally.** Models download on first start; nothing leaves your machine afterwards.
  Speech-to-text uses the GPU where available (Metal on Apple Silicon, CUDA on Linux).

```mermaid
flowchart LR
    subgraph Clients
        A[OpenAI SDKs and tools]
        B[Home Assistant]
        C[memo-dictate]
        D[Web playground]
    end
    subgraph memo
        H[HTTP / WebSocket API]
        W[Wyoming server]
        S[Speech-to-text<br/>NVIDIA Nemotron Streaming]
        T[Text-to-speech<br/>Kyutai Pocket TTS]
    end
    A & C & D --> H
    B --> W
    H & W --> S & T
```

## Quick start

memo runs on **Linux x86_64** (a CPU with AVX2, i.e. from about 2013 on; glibc 2.34+) and
**macOS on Apple Silicon**. The first start downloads the speech engine and models (about 1 GB);
after that it starts in seconds.

**Prebuilt binary**

```sh
# Linux
curl -fsSL https://github.com/frankmarazita/memo/releases/latest/download/memo-x86_64-linux.tar.gz | tar xz
./memo-x86_64-linux/memo

# macOS (Apple Silicon)
curl -fsSL https://github.com/frankmarazita/memo/releases/latest/download/memo-aarch64-macos.tar.gz | tar xz
./memo-aarch64-macos/memo
```

**Docker**

```sh
docker run -p 8000:8000 -p 10300:10300 \
  -v memo-cache:/root/.cache ghcr.io/frankmarazita/memo:latest
```

`docker-compose.yml` reserves an NVIDIA GPU; `docker-compose.cpu.yml` is for CPU-only hosts.

**From source**

```sh
cargo run --release
```

Then open <http://localhost:8000> for a playground that speaks and transcribes in the browser.

## Using it

```sh
# Text to speech (WAV)
curl -X POST localhost:8000/tts -H 'content-type: application/json' \
  -d '{"text": "Hello from memo.", "voice": "alba"}' -o hello.wav

# Speech to text
curl -F file=@hello.wav localhost:8000/stt
```

**OpenAI-compatible API** — point any OpenAI SDK or tool at `http://<host>:8000/v1`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
client.audio.speech.create(model="tts-1", voice="alloy", input="Hello!").write_to_file("hi.mp3")
print(client.audio.transcriptions.create(model="whisper-1", file=open("hi.mp3", "rb")).text)
```

The `model` field is ignored. OpenAI voice names map to the default voice; memo's own voice
names (e.g. `marius`) select that voice.

**Home Assistant** — add the *Wyoming Protocol* integration pointing at `<host>:10300`, then pick
memo as the speech-to-text and text-to-speech engine in your Assist pipeline.

## API

| Method | Path | |
|---|---|---|
| `POST` | `/stt` | Upload an audio file (wav, flac, mp3, ogg, m4a…) → `{"text"}` |
| `WS` | `/stt/live` | Send PCM16 frames (16 kHz, or `{"sample_rate": N}` first); receive `{"type": "partial", "text"}` as you speak; send `done` → `{"type": "final", "text"}` |
| `POST` | `/tts` | `{text, voice?, speed?}` → WAV |
| `WS` | `/tts/stream` | Send `{text, voice?, speed?}` → `{"event": "start", "sample_rate"}`, float32 PCM chunks, `{"event": "end"}` |
| `POST` | `/v1/audio/speech` | OpenAI-compatible; `mp3`, `opus`, `flac`, `wav`, `pcm` |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible; `json`, `text`, `verbose_json` |
| `GET` | `/v1/models` | OpenAI-compatible |
| `GET` | `/health` | Whether each model has loaded |
| TCP | `:10300` | Wyoming (speech-to-text and streaming text-to-speech) |

Opus output and some upload formats (webm) use `ffmpeg` if it's installed.

## Configuration

Environment variables (`memo --help` lists them too):

| Variable | Default | |
|---|---|---|
| `MEMO_HOST`, `MEMO_PORT` | `0.0.0.0`, `8000` | HTTP listener |
| `MEMO_WYOMING_HOST`, `MEMO_WYOMING_PORT` | `0.0.0.0`, `10300` | Wyoming listener; port `0` disables it |
| `MEMO_STT_DEVICE` | `gpu` | `gpu` or `cpu`; falls back to the CPU when there's no GPU |
| `MEMO_STT_MODEL` | `nvidia/nemotron-speech-streaming-en-0.6b` | Speech-to-text model |
| `MEMO_STT_RIGHT_CONTEXT` | `1` | Live chunk size in 80 ms frames: `0` 80 ms, `1` 160 ms, `6` 560 ms, `13` 1.12 s |
| `MEMO_STT_MAX_SECONDS` | `300` | Longest live transcription stream |
| `MEMO_STT_RUNTIME_DIR` | `~/.cache/memo` | Where the speech engine is downloaded |
| `MEMO_TTS_QUANTIZE` | `true` | Run text-to-speech with 8-bit weights: about a third faster, with no audible difference |
| `MEMO_LAZY_LOAD` | `false` | Load models on first request instead of in the background at startup |
| `RUST_LOG` | `info` | Log filter |

memo has no authentication; keep it on a trusted network (or behind a reverse proxy that adds it).

## Desktop dictation

`memo-dictate` types what you say into whichever window has focus, on any Linux desktop (X11 or
Wayland). Hold **Right Ctrl** to talk and the text is typed when you let go; tap it to dictate live,
with words typed as you speak, and tap again to stop. On desktops with a system tray, an icon
shows while the microphone is on.

It needs membership of the `input` group (to see the hotkey), [dotool](https://sr.ht/~geb/dotool/)
(to type; without it, text goes to the clipboard) and PipeWire. From the Linux release archive or a
source checkout:

```sh
MEMO_URL=http://your-memo-host:8000 ./install.sh     # crates/dictate/install.sh in a checkout
```

This installs a systemd user service. Settings live in `~/.config/memo/dictate.env` (`MEMO_URL`, and
`MEMO_HOTKEY` as an evdev key code; default `97`, Right Ctrl). `memo-dictate --check` confirms it can
reach the server.

If you use [keyd](https://github.com/rvaiya/keyd), it sends Left Ctrl for both Ctrl keys by default, so
the hotkey never fires. Add `rightcontrol = rightcontrol` under `[main]` in your keyd config, then run
`sudo keyd reload`.

## Development

```sh
cargo test --workspace                                   # unit and interface tests, no models needed
cargo run --release -p memo --example e2e -- http://localhost:8000   # every flow against a running server
```

## Credits

- Speech-to-text: [Nemotron Speech Streaming 0.6B](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
  on [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp), by NVIDIA.
- Text-to-speech: [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai, run through a
  vendored and extended copy of the [pocket-tts](https://github.com/babybirdprd/pocket-tts) Rust crate.

The models are downloaded from their publishers and are covered by their own licences; see the
linked model cards.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your
option.
