//! Kyutai Pocket TTS through the pure-Rust `pocket-tts` crate (Candle, CPU).
//!
//! The crate implements the b6369a24 model generation, so voices are that
//! model's eight precomputed embeddings.

use std::collections::HashMap;
use std::fs;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use hf_hub::api::sync::{Api, ApiRepo};
use hf_hub::{Repo, RepoType};
use memo_core::{EngineInfo, TextToSpeech};
use pocket_tts::{ModelState, TTSModel};

const REPO: &str = "kyutai/pocket-tts-without-voice-cloning";
const REVISION: &str = "d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3";
const CONFIG: &str = include_str!("../assets/pocket-b6369a24.yaml");
const VOICES: [&str; 8] = [
    "alba", "azelma", "cosette", "eponine", "fantine", "javert", "jean", "marius",
];

pub struct PocketTts {
    model: TTSModel,
    repo: ApiRepo,
    voices: Mutex<HashMap<String, ModelState>>,
}

impl PocketTts {
    pub fn new() -> Result<Self> {
        let repo = Api::new()?.repo(Repo::with_revision(
            REPO.into(),
            RepoType::Model,
            REVISION.into(),
        ));
        let weights = fs::read(
            repo.get("tts_b6369a24.safetensors")
                .context("downloading Pocket TTS weights")?,
        )?;
        let tokenizer = fs::read(
            repo.get("tokenizer.model")
                .context("downloading Pocket TTS tokenizer")?,
        )?;
        let model = TTSModel::load_from_bytes(CONFIG.as_bytes(), &weights, &tokenizer)?;
        Ok(Self {
            model,
            repo,
            voices: Mutex::new(HashMap::new()),
        })
    }

    fn voice_state(&self, voice: &str) -> Result<ModelState> {
        if !VOICES.contains(&voice) {
            bail!("unknown voice '{voice}'");
        }
        let mut cache = self.voices.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = cache.get(voice) {
            return Ok(state.clone());
        }
        let path = self.repo.get(&format!("embeddings/{voice}.safetensors"))?;
        let state = self.model.get_voice_state_from_prompt_file(path)?;
        cache.insert(voice.to_owned(), state.clone());
        Ok(state)
    }
}

impl TextToSpeech for PocketTts {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            id: "pocket-tts".into(),
            model: REPO.into(),
            vendor: "Kyutai Pocket TTS".into(),
            url: "https://github.com/kyutai-labs/pocket-tts".into(),
            languages: vec!["en".into()],
        }
    }

    fn sample_rate(&self) -> u32 {
        self.model.sample_rate as u32
    }

    fn voices(&self) -> Vec<String> {
        VOICES.iter().map(|v| (*v).to_owned()).collect()
    }

    fn default_voice(&self) -> String {
        "alba".into()
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        let state = self.voice_state(voice)?;
        for chunk in self.model.generate_stream(text, &state) {
            let samples: Vec<f32> = chunk?.flatten_all()?.to_vec1()?;
            if !sink(&samples) {
                break;
            }
        }
        Ok(())
    }
}
