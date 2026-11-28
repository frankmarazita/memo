use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result};
use memo_core::{EngineInfo, LiveTranscription, SpeechToText};

use super::Runtime;
use super::ffi::{self, AsrApi, Handle};

pub struct NemoStt {
    inner: Arc<Recognizer>,
    info: EngineInfo,
}

struct Recognizer {
    api: AsrApi,
    handle: Handle,
}

impl Drop for Recognizer {
    fn drop(&mut self) {
        // SAFETY: created by nemo_speech_asr_create; streams hold an Arc, so none remain.
        unsafe { (self.api.destroy)(self.handle.0) }
    }
}

impl NemoStt {
    /// `model` is a NeMo-Speech model name or alias; `right_context` sets the
    /// streaming look-ahead in 80 ms frames (1 = 160 ms chunks).
    pub fn new(
        runtime: &Runtime,
        model: &str,
        right_context: i32,
        languages: Vec<String>,
    ) -> Result<Self> {
        let files = runtime.pull(model)?;
        let file = files.get("asr").context("model has no ASR file")?;
        let path = &file.path;
        let api = AsrApi::load(&runtime.library("nemo_speech_asr_c"))?;

        let path_c = CString::new(path.to_string_lossy().as_bytes())?;
        let backend = ffi::AsrBackend {
            size: size_of::<ffi::AsrBackend>(),
            gpu: if runtime.uses_gpu() { 0 } else { -1 },
        };
        let model_cfg = ffi::AsrModel {
            size: size_of::<ffi::AsrModel>(),
            path: path_c.as_ptr(),
            name: ptr::null(),
        };
        // The CTC fields don't apply to this RNNT model but must be valid.
        let streaming = ffi::AsrStreaming {
            size: size_of::<ffi::AsrStreaming>(),
            chunk_size: 0.16,
            ctc_left_padding: 1.92,
            ctc_right_padding: 1.92,
            rnnt_right_context: right_context,
        };
        let endpointing = ffi::AsrEndpointing {
            size: size_of::<ffi::AsrEndpointing>(),
            enable: false,
            vad_based: false,
            stop_history_eou_ms: 0,
        };
        let config = ffi::AsrRecognizerConfig {
            size: size_of::<ffi::AsrRecognizerConfig>(),
            backend: &backend,
            model: &model_cfg,
            streaming: &streaming,
            decoder: ptr::null(),
            vad: ptr::null(),
            endpointing: &endpointing,
            postproc: ptr::null(),
            diar: ptr::null(),
            batching: ptr::null(),
            salm: ptr::null(),
        };
        let mut handle: *mut c_void = ptr::null_mut();
        // SAFETY: config and everything it points to outlive the call.
        api.check(unsafe { (api.create)(&config, &mut handle) })?;

        let model_name = file.repo.clone();
        let id = model_name
            .rsplit('/')
            .next()
            .unwrap_or(&model_name)
            .to_owned();
        let info = EngineInfo {
            url: format!("https://huggingface.co/{model_name}"),
            id,
            model: model_name,
            vendor: "NVIDIA".into(),
            languages,
        };
        Ok(Self {
            inner: Arc::new(Recognizer {
                api,
                handle: Handle(handle),
            }),
            info,
        })
    }
}

impl Recognizer {
    fn options(&self, interim: bool) -> ffi::AsrOptions {
        // SAFETY: returns a plain struct by value; layout matches the pinned header.
        let mut options = unsafe { (self.api.options_default)() };
        options.interim_results = interim;
        options.enable_automatic_punctuation = true;
        // No inverse text normalisation: it can rewrite already-streamed words
        // ("twenty two" -> "22") in the final transcript.
        options.verbatim_transcripts = true;
        options
    }

    /// Read a result's transcript and whether it's final, then free it.
    fn take(&self, result: *mut c_void) -> (String, bool) {
        // SAFETY: `result` came from the library and is destroyed exactly once here.
        unsafe {
            let text = if (self.api.result_alternative_count)(result) > 0 {
                ffi::lossy((self.api.result_transcript)(result, 0)).unwrap_or_default()
            } else {
                String::new()
            };
            let is_final = (self.api.result_is_final)(result);
            (self.api.result_destroy)(result);
            (text, is_final)
        }
    }
}

impl SpeechToText for NemoStt {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn transcribe(&self, pcm: &[f32], sample_rate: u32) -> Result<String> {
        let rec = &self.inner;
        let options = rec.options(false);
        let mut result: *mut c_void = ptr::null_mut();
        // SAFETY: pcm is valid for its length; result is freed by take().
        rec.api.check(unsafe {
            (rec.api.recognize_f32)(
                rec.handle.0,
                &options,
                pcm.as_ptr(),
                pcm.len(),
                sample_rate as i32,
                &mut result,
            )
        })?;
        Ok(if result.is_null() {
            String::new()
        } else {
            rec.take(result).0.trim().to_owned()
        })
    }

    fn start_live(&self, sample_rate: u32) -> Result<Box<dyn LiveTranscription>> {
        let rec = self.inner.clone();
        let options = rec.options(true);
        let mut stream: *mut c_void = ptr::null_mut();
        // SAFETY: options outlives the call; the stream is closed in Drop.
        rec.api
            .check(unsafe { (rec.api.streaming_recognize)(rec.handle.0, &options, &mut stream) })?;
        Ok(Box::new(NemoLive {
            rec,
            stream,
            rate: sample_rate as i32,
            finals: Vec::new(),
            interim: String::new(),
        }))
    }
}

struct NemoLive {
    rec: Arc<Recognizer>,
    stream: *mut c_void,
    rate: i32,
    finals: Vec<String>,
    interim: String,
}

// SAFETY: a stream is only touched through &mut self, i.e. by one caller at a time.
unsafe impl Send for NemoLive {}

impl NemoLive {
    fn drain(&mut self) -> Result<()> {
        loop {
            let mut result: *mut c_void = ptr::null_mut();
            // SAFETY: the stream is open; result ownership passes to take().
            self.rec
                .api
                .check(unsafe { (self.rec.api.stream_next)(self.stream, &mut result) })?;
            if result.is_null() {
                return Ok(());
            }
            let (text, is_final) = self.rec.take(result);
            if is_final {
                self.finals.push(text.trim().to_owned());
                self.interim.clear();
            } else {
                self.interim = text.trim().to_owned();
            }
        }
    }

    fn text(&self) -> String {
        self.finals
            .iter()
            .chain([&self.interim])
            .filter(|s| !s.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn close(&mut self) {
        if !self.stream.is_null() {
            // SAFETY: closed exactly once.
            unsafe { (self.rec.api.stream_close)(self.stream) };
            self.stream = ptr::null_mut();
        }
    }
}

impl LiveTranscription for NemoLive {
    fn feed(&mut self, pcm: &[f32]) -> Result<String> {
        if !pcm.is_empty() && !self.stream.is_null() {
            // SAFETY: pcm is valid for its length while the call runs.
            self.rec.api.check(unsafe {
                (self.rec.api.stream_push_f32)(self.stream, pcm.as_ptr(), pcm.len(), self.rate)
            })?;
            self.drain()?;
        }
        Ok(self.text())
    }

    fn finish(&mut self) -> Result<String> {
        if !self.stream.is_null() {
            // SAFETY: the stream is open.
            let finished = self
                .rec
                .api
                .check(unsafe { (self.rec.api.stream_finish)(self.stream) });
            let drained = finished.and_then(|()| self.drain());
            self.close();
            drained?;
        }
        Ok(self.text())
    }
}

impl Drop for NemoLive {
    fn drop(&mut self) {
        self.close();
    }
}
