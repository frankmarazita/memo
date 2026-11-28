use anyhow::Result;

/// Identity of an engine, as advertised to clients (Wyoming info, /v1/models).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineInfo {
    /// Short model id, e.g. "nemotron-speech-streaming-en-0.6b".
    pub id: String,
    /// Full model name, e.g. "nvidia/nemotron-speech-streaming-en-0.6b".
    pub model: String,
    pub vendor: String,
    pub url: String,
    pub languages: Vec<String>,
}

pub trait SpeechToText: Send + Sync {
    fn info(&self) -> EngineInfo;

    /// Transcribe a complete mono recording at any rate from 8-96 kHz.
    fn transcribe(&self, pcm: &[f32], sample_rate: u32) -> Result<String>;

    /// Start transcribing a live mono stream at a fixed rate.
    fn start_live(&self, sample_rate: u32) -> Result<Box<dyn LiveTranscription>>;
}

/// One live stream. The transcript is append-only: each result extends the last.
pub trait LiveTranscription: Send {
    /// Add audio and return the transcript so far.
    fn feed(&mut self, pcm: &[f32]) -> Result<String>;

    /// Flush the remaining audio and return the final transcript.
    fn finish(&mut self) -> Result<String>;
}

pub trait TextToSpeech: Send + Sync {
    fn info(&self) -> EngineInfo;

    fn sample_rate(&self) -> u32;

    fn voices(&self) -> Vec<String>;

    fn default_voice(&self) -> String;

    /// Stream mono audio for `text` to `sink` as it's generated. Generation
    /// stops early when `sink` returns false.
    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()>;
}
