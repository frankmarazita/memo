use std::env;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsEngine {
    Pocket,
    Magpie,
}

/// Settings from `MEMO_*` environment variables.
#[derive(Debug)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub stt_gpu: bool,
    pub stt_model: String,
    /// Streaming look-ahead in 80 ms frames: 0 -> 80 ms, 1 -> 160 ms, 6 -> 560 ms, 13 -> 1.12 s.
    pub stt_right_context: i32,
    pub stt_languages: Vec<String>,
    pub stt_max_seconds: f32,
    pub runtime_dir: PathBuf,
    pub tts_engine: TtsEngine,
    pub tts_model: String,
    pub lazy_load: bool,
    pub wyoming_host: String,
    /// 0 disables the Wyoming server.
    pub wyoming_port: u16,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let home = env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        Ok(Self {
            host: var("HOST", "0.0.0.0"),
            port: parse("PORT", 8000)?,
            stt_gpu: match var("STT_DEVICE", "gpu").as_str() {
                "cpu" => false,
                "gpu" | "cuda" | "metal" => true,
                other => bail!("MEMO_STT_DEVICE must be gpu or cpu, not {other:?}"),
            },
            stt_model: var("STT_MODEL", "nvidia/nemotron-speech-streaming-en-0.6b"),
            stt_right_context: parse("STT_RIGHT_CONTEXT", 1)?,
            stt_languages: var("STT_LANGUAGES", "en")
                .split(',')
                .map(|s| s.trim().to_owned())
                .collect(),
            stt_max_seconds: parse("STT_MAX_SECONDS", 300.0)?,
            runtime_dir: env::var_os("MEMO_STT_RUNTIME_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".cache/memo")),
            tts_engine: match var("TTS_ENGINE", "pocket").as_str() {
                "pocket" => TtsEngine::Pocket,
                "magpie" => TtsEngine::Magpie,
                other => bail!("MEMO_TTS_ENGINE must be pocket or magpie, not {other:?}"),
            },
            tts_model: var("TTS_MODEL", "magpie"),
            lazy_load: parse("LAZY_LOAD", false)?,
            wyoming_host: var("WYOMING_HOST", "0.0.0.0"),
            wyoming_port: parse("WYOMING_PORT", 10300)?,
        })
    }
}

fn var(name: &str, default: &str) -> String {
    env::var(format!("MEMO_{name}")).unwrap_or_else(|_| default.to_owned())
}

fn parse<T: std::str::FromStr>(name: &str, default: T) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    match env::var(format!("MEMO_{name}")) {
        Ok(value) => value
            .trim()
            .to_ascii_lowercase()
            .parse()
            .with_context(|| format!("MEMO_{name}={value}")),
        Err(_) => Ok(default),
    }
}
