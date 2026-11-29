//! Raw C ABI of NeMo-Speech.cpp v0.3.0 (include/nemo_speech/asr.h).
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

// SAFETY: recognizers are documented thread-safe; streams are
// only ever driven by one caller at a time (enforced by &mut).
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}
