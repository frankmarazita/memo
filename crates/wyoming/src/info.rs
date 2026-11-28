use memo_core::EngineInfo;
use serde_json::{Value, json};

/// The `info` event body: one ASR program and one TTS program.
pub fn info(stt: &EngineInfo, tts: &EngineInfo, voices: &[String]) -> Value {
    let attribution = |name: &str, url: &str| json!({"name": name, "url": url});
    json!({
        "asr": [{
            "name": "memo",
            "attribution": attribution("NVIDIA NeMo", &stt.url),
            "installed": true,
            "description": "memo speech-to-text",
            "version": null,
            "models": [{
                "name": stt.model,
                "attribution": attribution(&stt.vendor, &stt.url),
                "installed": true,
                "description": stt.id,
                "version": null,
                "languages": stt.languages,
            }],
            "supports_transcript_streaming": false,
            "requires_external_vad": true,
            "prefers_auto_gain_enabled": true,
            "prefers_noise_reduction_enabled": true,
        }],
        "tts": [{
            "name": "memo",
            "attribution": attribution(&tts.vendor, &tts.url),
            "installed": true,
            "description": "memo text-to-speech",
            "version": null,
            "voices": voices.iter().map(|name| json!({
                "name": name,
                "attribution": attribution(&tts.vendor, &tts.url),
                "installed": true,
                "description": name,
                "version": null,
                "languages": tts.languages,
                "speakers": null,
            })).collect::<Vec<_>>(),
            "supports_synthesize_streaming": true,
        }],
        "handle": [],
        "intent": [],
        "wake": [],
        "mic": [],
        "snd": [],
    })
}
