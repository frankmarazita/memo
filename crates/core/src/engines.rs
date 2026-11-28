use crate::{Lazy, SpeechToText, TextToSpeech};

/// The speech engines every interface shares, loaded on first use.
pub struct Engines {
    pub stt: Lazy<dyn SpeechToText>,
    pub tts: Lazy<dyn TextToSpeech>,
}
