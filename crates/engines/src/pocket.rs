//! Kyutai Pocket TTS ("english" model, as in Python pocket-tts 2.x), run in Rust
//! on the CPU through the vendored `pocket-tts` crate.

use std::collections::HashMap;
use std::fs;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use hf_hub::api::sync::{Api, ApiRepo};
use hf_hub::{Repo, RepoType};
use memo_core::{EngineInfo, TextToSpeech};
use pocket_tts::{ModelState, TTSModel};

const REPO: &str = "kyutai/pocket-tts-without-voice-cloning";
const MODEL_REVISION: &str = "d29db7978e464fb90cb3359ee0c69a273b9142cc";
const VOICE_REVISION: &str = "e041936c75475d350b405bc870bcf7c22da4e9e6";
const CONFIG: &str = include_str!("../../pocket-tts/config/english.yaml");
const DEFAULT_VOICE: &str = "alba";
const VOICES: [&str; 26] = [
    "alba",
    "anna",
    "azelma",
    "bill_boerst",
    "caro_davy",
    "charles",
    "cosette",
    "eponine",
    "estelle",
    "eve",
    "fantine",
    "george",
    "giovanni",
    "jane",
    "javert",
    "jean",
    "juergen",
    "lola",
    "marius",
    "mary",
    "michael",
    "paul",
    "peter_yearsley",
    "rafael",
    "stuart_bell",
    "vera",
];

pub struct PocketTts {
    model: TTSModel,
    voice_repo: ApiRepo,
    voices: Mutex<HashMap<String, ModelState>>,
}

impl PocketTts {
    /// `quantize` runs the transformer with 8-bit weights: about a third faster with
    /// no audible difference. It only applies when the build has the SIMD kernels
    /// for it (AVX2 or NEON); without them 8-bit would be slower, so f32 is kept.
    pub fn new(quantize: bool) -> Result<Self> {
        let api = Api::new()?;
        let model_repo = api.repo(Repo::with_revision(
            REPO.into(),
            RepoType::Model,
            MODEL_REVISION.into(),
        ));
        let voice_repo = api.repo(Repo::with_revision(
            REPO.into(),
            RepoType::Model,
            VOICE_REVISION.into(),
        ));
        let weights = fs::read(
            model_repo
                .get("languages/english/model.safetensors")
                .context("downloading Pocket TTS weights")?,
        )?;
        let tokenizer = fs::read(
            model_repo
                .get("languages/english/tokenizer.model")
                .context("downloading Pocket TTS tokenizer")?,
        )?;
        let mut model = TTSModel::load_from_bytes(CONFIG.as_bytes(), &weights, &tokenizer)?;
        if quantize && cfg!(any(target_feature = "avx2", target_feature = "neon")) {
            model.quantize()?;
        }
        Ok(Self {
            model,
            voice_repo,
            voices: Mutex::new(HashMap::new()),
        })
    }

    /// Voices are exported model states (the FlowLM already conditioned on the voice).
    fn voice_state(&self, voice: &str) -> Result<ModelState> {
        if !VOICES.contains(&voice) {
            bail!("unknown voice '{voice}'");
        }
        let mut cache = self.voices.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = cache.get(voice) {
            return Ok(state.clone());
        }
        let path = self
            .voice_repo
            .get(&format!("languages/english/embeddings/{voice}.safetensors"))?;
        let state = self.model.get_voice_state_from_model_state_file(path)?;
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
        DEFAULT_VOICE.into()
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
