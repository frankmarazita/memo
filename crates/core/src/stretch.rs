//! Pitch-preserving time-stretch (WSOLA). speed > 1.0 is faster.
//!
//! WSOLA rather than a phase vocoder: it keeps speech loudness and avoids the
//! phasey artefacts a phase vocoder produces on voice.

const FRAME: usize = 1024;
const HOP: usize = FRAME / 2;
const TOLERANCE: usize = 512;

pub fn wsola(input: &[f32], speed: f32) -> Vec<f32> {
    if (speed - 1.0).abs() < 1e-3 || input.len() < FRAME + 2 * TOLERANCE {
        return input.to_vec();
    }
    let window: Vec<f32> = (0..FRAME)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / FRAME as f32).cos())
        .collect();
    let target_len = (input.len() as f32 / speed).round() as usize;
    let mut out = vec![0.0f32; target_len + FRAME];
    let mut weight = vec![0.0f32; target_len + FRAME];

    let last_start = input.len() - FRAME;
    let mut previous: Option<usize> = None;
    let mut frame_index = 0usize;
    loop {
        let out_pos = frame_index * HOP;
        let nominal = (out_pos as f32 * speed).round() as usize;
        if nominal > last_start || out_pos >= target_len {
            break;
        }
        let start = match previous {
            None => nominal,
            Some(prev) => best_match(input, prev + HOP, nominal, last_start),
        };
        for i in 0..FRAME {
            out[out_pos + i] += input[start + i] * window[i];
            weight[out_pos + i] += window[i];
        }
        previous = Some(start);
        frame_index += 1;
    }
    for (sample, w) in out.iter_mut().zip(&weight) {
        if *w > 1e-3 {
            *sample /= w;
        }
    }
    out.truncate(target_len);
    out
}

/// The frame start near `nominal` whose first half best continues `natural`,
/// the frame that would have followed the previous one unmodified.
fn best_match(input: &[f32], natural: usize, nominal: usize, last_start: usize) -> usize {
    let natural = natural.min(last_start);
    let lo = nominal.saturating_sub(TOLERANCE);
    let hi = (nominal + TOLERANCE).min(last_start);
    let reference = &input[natural..natural + HOP];
    (lo..=hi)
        .max_by(|&a, &b| {
            let score = |s: usize| -> f32 {
                reference
                    .iter()
                    .zip(&input[s..s + HOP])
                    .map(|(x, y)| x * y)
                    .sum()
            };
            score(a).total_cmp(&score(b))
        })
        .unwrap_or(nominal.min(last_start))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 220.0 / 24_000.0).sin() * 0.5)
            .collect()
    }

    #[test]
    fn changes_length_by_speed() {
        let input = tone(48_000);
        assert_eq!(wsola(&input, 2.0).len(), 24_000);
        assert_eq!(wsola(&input, 0.5).len(), 96_000);
        assert_eq!(wsola(&input, 1.0), input);
    }

    #[test]
    fn keeps_loudness() {
        let input = tone(48_000);
        let rms = |x: &[f32]| (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt();
        let fast = wsola(&input, 1.5);
        let middle = &fast[2_000..fast.len() - 2_000];
        assert!(
            (rms(middle) - rms(&input)).abs() < 0.05,
            "{} vs {}",
            rms(middle),
            rms(&input)
        );
    }
}
