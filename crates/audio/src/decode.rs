use std::io::{Cursor, Write};
use std::process::Command;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const FFMPEG_RATE: u32 = 16_000;

#[derive(Debug, thiserror::Error)]
#[error("could not decode audio: {0}")]
pub struct DecodeError(String);

/// Decode an audio file to (mono f32 samples, sample rate).
///
/// Pure-Rust decoders cover wav, flac, mp3, ogg/vorbis and m4a/aac; anything
/// else (webm/opus, ...) goes through ffmpeg when it's installed.
pub fn decode(data: &[u8], extension: Option<&str>) -> Result<(Vec<f32>, u32), DecodeError> {
    match decode_native(data, extension) {
        Ok(decoded) => Ok(decoded),
        Err(native) => decode_ffmpeg(data, extension)
            .map(|pcm| (pcm, FFMPEG_RATE))
            .map_err(|ffmpeg| DecodeError(format!("{native}; ffmpeg: {ffmpeg}"))),
    }
}

fn decode_native(data: &[u8], extension: Option<&str>) -> Result<(Vec<f32>, u32), String> {
    let mut hint = Hint::new();
    if let Some(ext) = extension {
        hint.with_extension(ext);
    }
    let stream = MediaSourceStream::new(Box::new(Cursor::new(data.to_vec())), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| e.to_string())?;
    let mut format = probed.format;
    let track = format.default_track().ok_or("no audio track")?;
    let track_id = track.id;
    let total_frames = track.codec_params.n_frames;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| e.to_string())?;

    let mut mono = Vec::new();
    let mut rate = track.codec_params.sample_rate.unwrap_or(0);
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(e) => return Err(e.to_string()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(e.to_string()),
        };
        let spec = *decoded.spec();
        rate = spec.rate;
        let channels = spec.channels.count().max(1);
        let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buffer.copy_interleaved_ref(decoded);
        mono.extend(
            buffer
                .samples()
                .chunks_exact(channels)
                .map(|f| f.iter().sum::<f32>() / channels as f32),
        );
    }
    if rate == 0 {
        return Err("unknown sample rate".into());
    }
    // Some decoders (FLAC) return the padded final block; the header knows the real length.
    if let Some(frames) = total_frames {
        mono.truncate(frames as usize);
    }
    Ok((mono, rate))
}

/// ffmpeg reads from a temp file rather than a pipe because MP4/M4A often
/// put the index at the end and need seeking.
fn decode_ffmpeg(data: &[u8], extension: Option<&str>) -> Result<Vec<f32>, String> {
    let suffix = extension.map(|e| format!(".{e}")).unwrap_or_default();
    let mut file = tempfile::Builder::new()
        .suffix(&suffix)
        .tempfile()
        .map_err(|e| e.to_string())?;
    file.write_all(data).map_err(|e| e.to_string())?;
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(file.path())
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            &FFMPEG_RATE.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() || output.stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(if stderr.trim().is_empty() {
            "no audio decoded".into()
        } else {
            stderr.trim().into()
        });
    }
    Ok(output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{Format, encode};

    #[test]
    fn decodes_wav_and_flac() {
        let tone: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        for format in [Format::Wav, Format::Flac] {
            let bytes = encode(&tone, 16_000, format).unwrap();
            let (pcm, rate) = decode(&bytes, Some(format.extension())).unwrap();
            assert_eq!(rate, 16_000);
            assert_eq!(pcm.len(), 16_000, "{format:?}");
        }
    }

    #[test]
    fn decodes_mp3() {
        let tone: Vec<f32> = (0..24_000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let bytes = encode(&tone, 24_000, Format::Mp3).unwrap();
        let (pcm, rate) = decode(&bytes, Some("mp3")).unwrap();
        assert_eq!(rate, 24_000);
        assert!((pcm.len() as i64 - 24_000).abs() < 2_000, "{}", pcm.len());
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode(b"not audio", Some("wav")).is_err());
    }
}
