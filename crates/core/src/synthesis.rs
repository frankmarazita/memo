//! Text-to-speech use cases shared by every interface.

use anyhow::Result;

use crate::{TextToSpeech, stretch};

pub const MIN_SPEED: f32 = 0.5;
pub const MAX_SPEED: f32 = 2.0;

#[derive(Debug, thiserror::Error)]
#[error("unknown voice '{0}'")]
pub struct UnknownVoice(pub String);

/// The engine voice for a request: the default when none is given.
pub fn resolve_voice(
    tts: &dyn TextToSpeech,
    requested: Option<&str>,
) -> Result<String, UnknownVoice> {
    match requested {
        None | Some("") => Ok(tts.default_voice()),
        Some(name) if tts.voices().iter().any(|v| v == name) => Ok(name.to_owned()),
        Some(name) => Err(UnknownVoice(name.to_owned())),
    }
}

/// Stream speech at `speed`. At normal speed chunks pass straight through; at
/// any other speed the whole clip is stretched and sent at once.
pub fn synthesize(
    tts: &dyn TextToSpeech,
    text: &str,
    voice: &str,
    speed: f32,
    sink: &mut dyn FnMut(&[f32]) -> bool,
) -> Result<()> {
    let speed = speed.clamp(MIN_SPEED, MAX_SPEED);
    if (speed - 1.0).abs() < 1e-3 {
        return tts.synthesize(text, voice, sink);
    }
    let audio = synthesize_all(tts, text, voice, 1.0)?;
    sink(&stretch::wsola(&audio, speed));
    Ok(())
}

pub fn synthesize_all(
    tts: &dyn TextToSpeech,
    text: &str,
    voice: &str,
    speed: f32,
) -> Result<Vec<f32>> {
    let mut audio = Vec::new();
    tts.synthesize(text, voice, &mut |chunk| {
        audio.extend_from_slice(chunk);
        true
    })?;
    let speed = speed.clamp(MIN_SPEED, MAX_SPEED);
    Ok(if (speed - 1.0).abs() < 1e-3 {
        audio
    } else {
        stretch::wsola(&audio, speed)
    })
}
