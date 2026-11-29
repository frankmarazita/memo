# pocket-tts (vendored)

A Rust/Candle implementation of [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts),
vendored from [babybirdprd/pocket-tts](https://github.com/babybirdprd/pocket-tts) 0.6.2
(MIT OR Apache-2.0, see `LICENSE`).

The upstream crate follows Python pocket-tts 1.0.1 (model `b6369a24`). This copy also runs the
language models of Python pocket-tts 2.x (e.g. `english`, with 26 voices):

- Mimi `inner_dim`/`outer_dim` for the encoder downsample and decoder upsample.
- `insert_bos_before_voice`: a learned embedding before voice prompts.
- Predefined voices as exported model states (`get_voice_state_from_model_state_file`).
- 2.x text handling: optional short-input padding and semicolon replacement,
  `model_recommended_frames_after_eos`, token-boundary sentence splitting with a comma
  fallback, and token-based generation length.
- Fixes: the frame that reaches the end-of-speech margin is not emitted (as in Python), and
  SentencePiece byte-fallback pieces decode to UTF-8.

WASM support, benchmarks and the MKL backend were removed.

## Parity

The port was checked against Python pocket-tts 2.1.0 (`english` model, voice `alba`) at
temperature 0: tokenization and sentence chunks matched exactly, generated audio had the same
length, every FlowLM step matched with teacher forcing (cosine >= 0.99999), and the codec
reproduced Python's audio from Python's latents (correlation 1.0). Free-running audio drifts
slightly (correlation 0.91-0.996) from floating-point accumulation over the steps.
