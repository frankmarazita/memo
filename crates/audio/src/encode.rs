use std::io::{Cursor, Write};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow};
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use memo_core::pcm::{f32_to_i16, f32_to_i16le};
use mp3lame_encoder::{Builder, FlushNoGap, MonoPcm};

/// Opus output needs ffmpeg, which isn't installed.
#[derive(Debug, thiserror::Error)]
#[error("opus output needs ffmpeg on the server")]
pub struct FfmpegMissing;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Mp3,
    Opus,
    Flac,
    Wav,
    Pcm,
}

impl Format {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "mp3" => Self::Mp3,
            "opus" => Self::Opus,
            "flac" => Self::Flac,
            "wav" => Self::Wav,
            "pcm" => Self::Pcm,
            _ => return None,
        })
    }

    pub fn media_type(self) -> &'static str {
        match self {
            Self::Mp3 => "audio/mpeg",
            Self::Opus => "audio/ogg",
            Self::Flac => "audio/flac",
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Opus => "ogg",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Pcm => "pcm",
        }
    }
}

/// Encode mono f32 audio. `Pcm` is raw little-endian PCM16.
pub fn encode(pcm: &[f32], sample_rate: u32, format: Format) -> Result<Vec<u8>> {
    match format {
        Format::Pcm => Ok(f32_to_i16le(pcm)),
        Format::Wav => wav(pcm, sample_rate),
        Format::Flac => flac(pcm, sample_rate),
        Format::Mp3 => mp3(pcm, sample_rate),
        Format::Opus => opus(pcm, sample_rate),
    }
}

pub fn wav(pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut out = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut out, spec)?;
    for &sample in pcm {
        writer.write_sample(f32_to_i16(sample))?;
    }
    writer.finalize()?;
    Ok(out.into_inner())
}

fn flac(pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let samples: Vec<i32> = pcm.iter().map(|&s| i32::from(f32_to_i16(s))).collect();
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| anyhow!("flac config: {e:?}"))?;
    let source = flacenc::source::MemSource::from_samples(&samples, 1, 16, sample_rate as usize);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| anyhow!("flac encode: {e:?}"))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| anyhow!("flac write: {e:?}"))?;
    Ok(sink.as_slice().to_vec())
}

fn mp3(pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut builder = Builder::new().context("mp3 encoder")?;
    builder
        .set_num_channels(1)
        .map_err(|e| anyhow!("mp3 channels: {e}"))?;
    builder
        .set_sample_rate(sample_rate)
        .map_err(|e| anyhow!("mp3 rate: {e}"))?;
    builder
        .set_brate(mp3lame_encoder::Bitrate::Kbps64)
        .map_err(|e| anyhow!("mp3 bitrate: {e}"))?;
    let mut encoder = builder.build().map_err(|e| anyhow!("mp3 encoder: {e}"))?;
    let samples: Vec<i16> = pcm.iter().map(|&s| f32_to_i16(s)).collect();
    let mut out = Vec::with_capacity(mp3lame_encoder::max_required_buffer_size(samples.len()));
    encoder
        .encode_to_vec(MonoPcm(&samples), &mut out)
        .map_err(|e| anyhow!("mp3 encode: {e}"))?;
    encoder
        .flush_to_vec::<FlushNoGap>(&mut out)
        .map_err(|e| anyhow!("mp3 flush: {e}"))?;
    Ok(out)
}

/// Ogg/Opus through ffmpeg: there's no mature pure-Rust Opus encoder.
fn opus(pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ac",
            "1",
        ])
        .args([
            "-ar",
            &sample_rate.to_string(),
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-f",
            "ogg",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| FfmpegMissing)?;
    let input = f32_to_i16le(pcm);
    let mut stdin = child.stdin.take().context("ffmpeg stdin")?;
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let output = child.wait_with_output()?;
    writer
        .join()
        .map_err(|_| anyhow!("ffmpeg writer panicked"))??;
    if !output.status.success() {
        return Err(anyhow!(
            "ffmpeg: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(output.stdout)
}
