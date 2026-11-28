//! memo's domain: speech engine ports and the pure logic around them.

pub mod engines;
pub mod lazy;
pub mod pcm;
pub mod speech;
pub mod stretch;
pub mod synthesis;
#[cfg(feature = "tasks")]
pub mod tasks;
#[cfg(feature = "testing")]
pub mod testing;
pub mod text;

pub use engines::Engines;
pub use lazy::Lazy;
pub use speech::{EngineInfo, LiveTranscription, SpeechToText, TextToSpeech};
