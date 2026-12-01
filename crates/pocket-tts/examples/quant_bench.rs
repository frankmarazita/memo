//! Compare the f32 FlowLM with 8-bit (Q8_0) weights: speed, temperature-0
//! agreement, and sample clips.
//!
//!     cargo run --release -p pocket-tts --example quant_bench -- <out dir>

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Tensor};
use hf_hub::api::sync::Api;
use hf_hub::{Repo, RepoType};
use pocket_tts::{ModelState, TTSModel};

const REPO: &str = "kyutai/pocket-tts-without-voice-cloning";
const MODEL_REVISION: &str = "d29db7978e464fb90cb3359ee0c69a273b9142cc";
const VOICE_REVISION: &str = "e041936c75475d350b405bc870bcf7c22da4e9e6";
const TEXTS: [(&str, &str); 3] = [
    ("short", "Turn on the kitchen lights."),
    (
        "medium",
        "It is twenty two degrees inside, and the forecast says light rain this afternoon with a cool change tonight.",
    ),
    (
        "long",
        "Here is a longer reply of the kind a voice assistant gives. The living room lights are on, the front door is locked, and the dishwasher will finish in about twenty minutes. Tomorrow looks sunny with a top of twenty six, so it might be a good day to do the washing.",
    ),
];

fn main() -> Result<()> {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("usage: quant_bench <out dir>")?,
    );
    fs::create_dir_all(&out)?;
    let api = Api::new()?;
    let repo = api.repo(Repo::with_revision(
        REPO.into(),
        RepoType::Model,
        MODEL_REVISION.into(),
    ));
    let voices = api.repo(Repo::with_revision(
        REPO.into(),
        RepoType::Model,
        VOICE_REVISION.into(),
    ));
    let weights = fs::read(repo.get("languages/english/model.safetensors")?)?;
    let tokenizer = fs::read(repo.get("languages/english/tokenizer.model")?)?;
    let voice_path = voices.get("languages/english/embeddings/alba.safetensors")?;
    let config = include_bytes!("../config/english.yaml");
    let load = |temp: f32, quantize: bool| -> Result<TTSModel> {
        let mut model =
            TTSModel::load_from_bytes_with_params(config, &weights, &tokenizer, temp, 1, -4.0)?;
        if quantize {
            model.quantize()?;
        }
        Ok(model)
    };

    for (label, quantize) in [("f32", false), ("q8", true)] {
        let model = load(0.7, quantize)?;
        let voice = model.get_voice_state_from_model_state_file(&voice_path)?;
        speed(&model, &voice, TEXTS[0].1, 1)?;
        for (name, text) in TEXTS {
            let (rtf, first_ms, seconds) = speed(&model, &voice, text, 3)?;
            println!(
                "{label:4} {name:6} {seconds:5.1}s audio: {rtf:5.2}x real time, first audio {first_ms:4.0}ms"
            );
            let audio = generate(&model, &voice, text)?;
            write_wav(
                &out.join(format!("{label}_{name}.wav")),
                &audio,
                model.sample_rate,
            )?;
        }
    }

    // Temperature 0 removes sampling noise, so differences come only from quantization.
    let float = load(0.0, false)?;
    let quant = load(0.0, true)?;
    let voice = float.get_voice_state_from_model_state_file(&voice_path)?;
    for (name, text) in TEXTS {
        let chunk = &float.split_into_best_sentences(text)[0];
        let reference = latents(&float, chunk, &voice, None, 300)?;
        let forced = latents(&quant, chunk, &voice, Some(&reference), reference.len())?;
        let cosines: Vec<f64> = reference
            .iter()
            .zip(&forced)
            .map(|(a, b)| cosine(a, b))
            .collect();
        let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
        let lowest = cosines.iter().copied().fold(1.0, f64::min);
        let a = generate(&float, &voice, text)?;
        let b = generate(&quant, &voice, text)?;
        println!(
            "temp0 {name:6} per-step cosine mean {mean:.5} lowest {lowest:.5}; length f32 {:.2}s q8 {:.2}s",
            a.len() as f64 / float.sample_rate as f64,
            b.len() as f64 / float.sample_rate as f64
        );
        write_wav(
            &out.join(format!("t0_f32_{name}.wav")),
            &a,
            float.sample_rate,
        )?;
        write_wav(
            &out.join(format!("t0_q8_{name}.wav")),
            &b,
            float.sample_rate,
        )?;
    }
    Ok(())
}

fn generate(model: &TTSModel, voice: &ModelState, text: &str) -> Result<Vec<f32>> {
    let mut audio = Vec::new();
    for chunk in model.generate_stream(text, voice) {
        audio.extend(chunk?.flatten_all()?.to_vec1::<f32>()?);
    }
    Ok(audio)
}

/// Medians over `runs` of speed vs real time and first-audio ms, plus audio seconds.
fn speed(model: &TTSModel, voice: &ModelState, text: &str, runs: usize) -> Result<(f64, f64, f64)> {
    let (mut rtfs, mut firsts, mut seconds) = (Vec::new(), Vec::new(), 0.0);
    for _ in 0..runs {
        let started = Instant::now();
        let (mut first, mut samples) = (None, 0usize);
        for chunk in model.generate_stream(text, voice) {
            samples += chunk?.elem_count();
            first.get_or_insert(started.elapsed().as_secs_f64() * 1000.0);
        }
        seconds = samples as f64 / model.sample_rate as f64;
        rtfs.push(seconds / started.elapsed().as_secs_f64());
        firsts.push(first.unwrap_or_default());
    }
    Ok((median(rtfs), median(firsts), seconds))
}

/// FlowLM latents step by step. With `forced`, each step is fed the reference's
/// previous latent instead of its own, so differences can't accumulate.
fn latents(
    model: &TTSModel,
    chunk: &str,
    voice: &ModelState,
    forced: Option<&[Vec<f32>]>,
    max_steps: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut state = voice.clone();
    let tokens = model.conditioner.prepare(chunk, &model.device)?;
    let text = model.conditioner.forward(&tokens)?;
    model.flow_lm.transformer.forward(&text, &mut state, 0)?;
    let time = model.flow_lm.flow_net.compute_time_embeddings(
        model.lsd_decode_steps,
        &model.device,
        DType::F32,
    )?;
    let empty = Tensor::zeros((1, 0, model.dim), DType::F32, &model.device)?;
    let mut input = model.flow_lm.bos_emb.clone().reshape((1, 1, model.ldim))?;
    let mut out = Vec::new();
    for step in 0..max_steps {
        let (latent, eos) = model.flow_lm.forward(
            &input,
            &empty,
            &mut state,
            &time,
            model.temp,
            model.eos_threshold,
            step,
        )?;
        out.push(latent.flatten_all()?.to_vec1::<f32>()?);
        input = match forced {
            Some(reference) => {
                Tensor::from_slice(&reference[step], (1, 1, model.ldim), &model.device)?
            }
            None => latent.reshape((1, 1, model.ldim))?,
        };
        if forced.is_none() && eos {
            break;
        }
    }
    Ok(out)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn write_wav(path: &Path, samples: &[f32], rate: usize) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}
