//! Raw C ABI of NeMo-Speech.cpp v0.3.0 (include/nemo_speech/{asr,tts}.h).
//!
//! Struct layouts must match the pinned headers exactly: the library returns
//! some of them by value.

#![allow(dead_code)]

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use libloading::Library;

pub type Status = i32;
pub const OK: Status = 0;
pub const CANCELLED: Status = 4;

#[repr(C)]
pub struct AsrBackend {
    pub size: usize,
    pub gpu: i32,
}

#[repr(C)]
pub struct AsrModel {
    pub size: usize,
    pub path: *const c_char,
    pub name: *const c_char,
}

#[repr(C)]
pub struct AsrStreaming {
    pub size: usize,
    pub chunk_size: f32,
    pub ctc_left_padding: f32,
    pub ctc_right_padding: f32,
    pub rnnt_right_context: i32,
}

#[repr(C)]
pub struct AsrEndpointing {
    pub size: usize,
    pub enable: bool,
    pub vad_based: bool,
    pub stop_history_eou_ms: i32,
}

#[repr(C)]
pub struct AsrRecognizerConfig {
    pub size: usize,
    pub backend: *const AsrBackend,
    pub model: *const AsrModel,
    pub streaming: *const AsrStreaming,
    pub decoder: *const c_void,
    pub vad: *const c_void,
    pub endpointing: *const AsrEndpointing,
    pub postproc: *const c_void,
    pub diar: *const c_void,
    pub batching: *const c_void,
    pub salm: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AsrOptions {
    pub size: usize,
    pub request_id: *const c_char,
    pub language_code: *const c_char,
    pub interim_results: bool,
    pub enable_word_time_offsets: bool,
    pub enable_automatic_punctuation: bool,
    pub verbatim_transcripts: bool,
    pub profanity_filter: bool,
    pub stop_history_eou_ms: i32,
    pub speech_contexts: *const c_void,
    pub speech_context_count: usize,
    pub max_alternatives: i32,
    pub enable_speaker_diarization: bool,
    pub max_speaker_count: i32,
}

pub struct AsrApi {
    _lib: Library,
    pub options_default: unsafe extern "C" fn() -> AsrOptions,
    pub create: unsafe extern "C" fn(*const AsrRecognizerConfig, *mut *mut c_void) -> Status,
    pub destroy: unsafe extern "C" fn(*mut c_void),
    pub recognize_f32: unsafe extern "C" fn(
        *mut c_void,
        *const AsrOptions,
        *const f32,
        usize,
        i32,
        *mut *mut c_void,
    ) -> Status,
    pub streaming_recognize:
        unsafe extern "C" fn(*mut c_void, *const AsrOptions, *mut *mut c_void) -> Status,
    pub stream_push_f32: unsafe extern "C" fn(*mut c_void, *const f32, usize, i32) -> Status,
    pub stream_finish: unsafe extern "C" fn(*mut c_void) -> Status,
    pub stream_next: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> Status,
    pub stream_close: unsafe extern "C" fn(*mut c_void),
    pub result_is_final: unsafe extern "C" fn(*const c_void) -> bool,
    pub result_alternative_count: unsafe extern "C" fn(*const c_void) -> usize,
    pub result_transcript: unsafe extern "C" fn(*const c_void, usize) -> *const c_char,
    pub result_destroy: unsafe extern "C" fn(*mut c_void),
    pub last_error: unsafe extern "C" fn() -> *const c_char,
}

#[repr(C)]
pub struct TtsModelConfig {
    pub size: usize,
    pub magpie_model: *const c_char,
    pub codec_model: *const c_char,
    pub tokenizer_model_dir: *const c_char,
    pub text_normalizer_model_dir: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TtsRuntimeConfig {
    pub size: usize,
    pub speaker: i32,
    pub threads: i32,
    pub codec_threads: i32,
    pub seed: i32,
    pub steps: i32,
    pub top_k: i32,
    pub chunk_frames: i32,
    pub codec_queue_depth: i32,
    pub codec_history_frames: i32,
    pub codec_future_frames: i32,
    pub window_ms: i32,
    pub temperature: f32,
    pub override_temperature: bool,
    pub cfg_scale: f32,
    pub override_cfg_scale: bool,
    pub use_cfg: bool,
    pub use_local_transformer: bool,
    pub use_kv_cache: bool,
    pub use_stateful_codec: bool,
    pub codec_cpu: bool,
    pub flush_partial_chunk: bool,
    pub verbose: bool,
    pub lt_backend: i32,
    pub sampling_backend: i32,
    pub uma_mode: i32,
    pub longform_mode: i32,
    pub lt_fp32: bool,
}

#[repr(C)]
pub struct TtsSynthesizerConfig {
    pub size: usize,
    pub model: *const TtsModelConfig,
    pub runtime: *const TtsRuntimeConfig,
    pub default_language_code: *const c_char,
    pub default_voice_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TtsOptions {
    pub size: usize,
    pub request_id: *const c_char,
    pub language_code: *const c_char,
    pub speaker: i32,
    pub seed: i32,
    pub steps: i32,
    pub top_k: i32,
    pub temperature: f32,
    pub override_temperature: bool,
    pub cfg_scale: f32,
    pub override_cfg_scale: bool,
    pub voice_name: *const c_char,
    pub output_sample_rate: i32,
}

#[repr(C)]
pub struct TtsStats {
    pub size: usize,
    pub sample_rate: i32,
    pub generated_frames: i32,
    pub chunks: i32,
    pub e2e_chunks: i32,
    pub samples_written: u64,
    pub timings: [f64; 35],
}

impl TtsStats {
    pub fn empty() -> Self {
        Self {
            size: std::mem::size_of::<Self>(),
            sample_rate: 0,
            generated_frames: 0,
            chunks: 0,
            e2e_chunks: 0,
            samples_written: 0,
            timings: [0.0; 35],
        }
    }
}

pub type TtsPcmCallback = unsafe extern "C" fn(*const u8, usize, *mut c_void) -> bool;

pub struct TtsApi {
    _lib: Library,
    pub runtime_config_default: unsafe extern "C" fn() -> TtsRuntimeConfig,
    pub options_default: unsafe extern "C" fn() -> TtsOptions,
    pub create: unsafe extern "C" fn(*const TtsSynthesizerConfig, *mut *mut c_void) -> Status,
    pub destroy: unsafe extern "C" fn(*mut c_void),
    pub sample_rate: unsafe extern "C" fn(*const c_void) -> i32,
    pub speaker_count: unsafe extern "C" fn(*const c_void) -> i32,
    pub speaker_name: unsafe extern "C" fn(*const c_void, usize) -> *const c_char,
    pub synthesize_text: unsafe extern "C" fn(
        *mut c_void,
        *const TtsOptions,
        *const c_char,
        TtsPcmCallback,
        *mut c_void,
        *mut TtsStats,
    ) -> Status,
    pub last_error: unsafe extern "C" fn() -> *const c_char,
}

macro_rules! symbols {
    ($lib:expr, $ty:ident { $($field:ident = $name:literal),* $(,)? }) => {{
        let lib = $lib;
        // SAFETY: each symbol's signature matches the pinned C header.
        unsafe {
            $ty {
                $($field: *lib.get(concat!($name, "\0").as_bytes()).with_context(|| $name)?,)*
                _lib: lib,
            }
        }
    }};
}

impl AsrApi {
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: loading the pinned NeMo-Speech.cpp ASR library.
        let lib =
            unsafe { Library::new(path) }.with_context(|| format!("loading {}", path.display()))?;
        Ok(symbols!(lib, AsrApi {
            options_default = "nemo_speech_asr_recognition_options_default",
            create = "nemo_speech_asr_create",
            destroy = "nemo_speech_asr_destroy",
            recognize_f32 = "nemo_speech_asr_recognize_f32",
            streaming_recognize = "nemo_speech_asr_streaming_recognize",
            stream_push_f32 = "nemo_speech_asr_stream_push_f32",
            stream_finish = "nemo_speech_asr_stream_finish",
            stream_next = "nemo_speech_asr_stream_next",
            stream_close = "nemo_speech_asr_stream_close",
            result_is_final = "nemo_speech_asr_result_is_final",
            result_alternative_count = "nemo_speech_asr_result_alternative_count",
            result_transcript = "nemo_speech_asr_result_transcript",
            result_destroy = "nemo_speech_asr_result_destroy",
            last_error = "nemo_speech_asr_last_error",
        }))
    }

    pub fn check(&self, status: Status) -> Result<()> {
        // SAFETY: last_error returns a thread-local C string or null.
        check(status, unsafe { (self.last_error)() })
    }
}

impl TtsApi {
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: loading the pinned NeMo-Speech.cpp TTS library.
        let lib =
            unsafe { Library::new(path) }.with_context(|| format!("loading {}", path.display()))?;
        Ok(symbols!(lib, TtsApi {
            runtime_config_default = "nemo_speech_tts_runtime_config_default",
            options_default = "nemo_speech_tts_synthesis_options_default",
            create = "nemo_speech_tts_create",
            destroy = "nemo_speech_tts_destroy",
            sample_rate = "nemo_speech_tts_sample_rate",
            speaker_count = "nemo_speech_tts_speaker_count",
            speaker_name = "nemo_speech_tts_speaker_name",
            synthesize_text = "nemo_speech_tts_synthesize_text",
            last_error = "nemo_speech_tts_last_error",
        }))
    }

    pub fn check(&self, status: Status) -> Result<()> {
        // SAFETY: last_error returns a thread-local C string or null.
        check(status, unsafe { (self.last_error)() })
    }
}

fn check(status: Status, message: *const c_char) -> Result<()> {
    if status == OK {
        return Ok(());
    }
    Err(anyhow!(
        "speech engine error {status}: {}",
        lossy(message).unwrap_or_else(|| "unknown".into())
    ))
}

/// Copy a C string owned by the library.
pub fn lossy(ptr: *const c_char) -> Option<String> {
    // SAFETY: the library returns null or a valid NUL-terminated string.
    (!ptr.is_null()).then(|| {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    })
}

/// An opaque handle that the library documents as safe to share between threads.
pub struct Handle(pub *mut c_void);

// SAFETY: recognizers and synthesizers are documented thread-safe; streams are
// only ever driven by one caller at a time (enforced by &mut).
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}
