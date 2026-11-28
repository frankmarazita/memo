use std::ffi::{CString, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Mutex;

use anyhow::{Context, Result};
use memo_core::pcm::i16le_to_f32;
use memo_core::{EngineInfo, TextToSpeech};

use super::Runtime;
use super::ffi::{self, Handle, TtsApi};

/// NVIDIA MagpieTTS through NeMo-Speech.cpp.
pub struct MagpieTts {
    api: TtsApi,
    handle: Handle,
    // The C ABI doesn't promise concurrent synthesis on one synthesizer.
    lock: Mutex<()>,
    sample_rate: u32,
    voices: Vec<String>,
    info: EngineInfo,
}

impl MagpieTts {
    pub fn new(runtime: &Runtime, model: &str) -> Result<Self> {
        let files = runtime.pull(model)?;
        let path = |role: &str| -> Result<CString> {
            let file = files
                .get(role)
                .with_context(|| format!("{model} has no {role} file"))?;
            Ok(CString::new(file.path.to_string_lossy().as_bytes())?)
        };
        let (magpie, codec, tokenizer) = (path("tts")?, path("codec")?, path("tokenizer")?);
        let api = TtsApi::load(&runtime.library("nemo_speech_tts"))?;

        let model_cfg = ffi::TtsModelConfig {
            size: size_of::<ffi::TtsModelConfig>(),
            magpie_model: magpie.as_ptr(),
            codec_model: codec.as_ptr(),
            tokenizer_model_dir: tokenizer.as_ptr(),
            text_normalizer_model_dir: ptr::null(),
        };
        // SAFETY: returns a plain struct by value; layout matches the pinned header.
        let runtime_cfg = unsafe { (api.runtime_config_default)() };
        let config = ffi::TtsSynthesizerConfig {
            size: size_of::<ffi::TtsSynthesizerConfig>(),
            model: &model_cfg,
            runtime: &runtime_cfg,
            default_language_code: ptr::null(),
            default_voice_name: ptr::null(),
        };
        let mut handle: *mut c_void = ptr::null_mut();
        // SAFETY: config and the strings it points to outlive the call.
        api.check(unsafe { (api.create)(&config, &mut handle) })?;
        let handle = Handle(handle);

        // SAFETY: handle is a live synthesizer.
        let (sample_rate, count) =
            unsafe { ((api.sample_rate)(handle.0), (api.speaker_count)(handle.0)) };
        let voices = (0..count.max(0) as usize)
            // SAFETY: index is within speaker_count.
            .filter_map(|i| ffi::lossy(unsafe { (api.speaker_name)(handle.0, i) }))
            .collect();
        let repo = files
            .get("tts")
            .map(|f| f.repo.clone())
            .unwrap_or_else(|| model.to_owned());
        let info = EngineInfo {
            id: "magpie-tts".into(),
            url: format!("https://huggingface.co/{repo}"),
            model: repo,
            vendor: "NVIDIA MagpieTTS".into(),
            languages: vec!["en".into()],
        };
        Ok(Self {
            api,
            handle,
            lock: Mutex::new(()),
            sample_rate: sample_rate as u32,
            voices,
            info,
        })
    }
}

type Sink<'a> = &'a mut dyn FnMut(&[f32]) -> bool;

unsafe extern "C" fn on_pcm(pcm: *const u8, len: usize, user: *mut c_void) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user` is the &mut Sink passed to synthesize_text for this call,
        // and `pcm` is valid for `len` bytes during the callback.
        let sink = unsafe { &mut *user.cast::<Sink>() };
        let bytes = unsafe { std::slice::from_raw_parts(pcm, len) };
        sink(&i16le_to_f32(bytes))
    }))
    .unwrap_or(false)
}

impl TextToSpeech for MagpieTts {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn voices(&self) -> Vec<String> {
        self.voices.clone()
    }

    fn default_voice(&self) -> String {
        self.voices.first().cloned().unwrap_or_default()
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        let text = CString::new(text)?;
        let voice = CString::new(voice)?;
        // SAFETY: returns a plain struct by value; layout matches the pinned header.
        let mut options = unsafe { (self.api.options_default)() };
        options.speaker = -1;
        options.voice_name = voice.as_ptr();
        let mut stats = ffi::TtsStats::empty();
        let mut sink: Sink = sink;
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: every pointer outlives the call; on_pcm only runs during it.
        let status = unsafe {
            (self.api.synthesize_text)(
                self.handle.0,
                &options,
                text.as_ptr(),
                on_pcm,
                (&mut sink as *mut Sink).cast(),
                &mut stats,
            )
        };
        if status == ffi::CANCELLED {
            Ok(())
        } else {
            self.api.check(status)
        }
    }
}

impl Drop for MagpieTts {
    fn drop(&mut self) {
        // SAFETY: created by nemo_speech_tts_create and destroyed once.
        unsafe { (self.api.destroy)(self.handle.0) }
    }
}
