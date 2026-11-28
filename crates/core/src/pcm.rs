//! Conversions between little-endian PCM16 bytes and f32 samples in [-1, 1].

pub fn i16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
        .collect()
}

pub fn f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0) as i16
}

pub fn f32_to_i16le(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|&s| f32_to_i16(s).to_le_bytes())
        .collect()
}

/// Mix interleaved PCM16 down to mono f32.
pub fn i16le_to_mono_f32(bytes: &[u8], channels: usize) -> Vec<f32> {
    let samples = i16le_to_f32(bytes);
    if channels <= 1 {
        return samples;
    }
    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_clips() {
        let bytes = f32_to_i16le(&[0.0, 0.5, -1.0, 2.0]);
        let back = i16le_to_f32(&bytes);
        assert_eq!(back.len(), 4);
        assert!((back[1] - 0.5).abs() < 1e-3);
        assert!((back[3] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn downmixes_stereo() {
        let bytes = [f32_to_i16le(&[0.5, -0.5]), f32_to_i16le(&[1.0, 1.0])].concat();
        let mono = i16le_to_mono_f32(&bytes, 2);
        assert_eq!(mono.len(), 2);
        assert!(mono[0].abs() < 1e-3 && (mono[1] - 1.0).abs() < 1e-3);
    }
}
