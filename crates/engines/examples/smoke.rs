//! Exercise every engine against the real runtime: cargo run --release --example smoke -p memo-engines

use std::path::PathBuf;
use std::time::Instant;

use memo_core::{SpeechToText, TextToSpeech};
use memo_engines::nemo::{MagpieTts, NemoStt, Runtime};
use memo_engines::pocket::PocketTts;

const TEXT: &str = "The kitchen lights are now on. It is twenty two degrees inside.";

fn main() -> anyhow::Result<()> {
    let root = PathBuf::from(std::env::var("HOME")?).join(".cache/memo");
    let t = Instant::now();
    let runtime = Runtime::ensure(&root, true)?;
    println!(
        "runtime ready in {:.1}s (gpu: {})",
        t.elapsed().as_secs_f32(),
        runtime.uses_gpu()
    );

    let t = Instant::now();
    let stt = NemoStt::new(&runtime, "nemotron-en", 1, vec!["en".into()])?;
    println!(
        "stt loaded in {:.1}s: {:?}",
        t.elapsed().as_secs_f32(),
        stt.info().model
    );

    let t = Instant::now();
    let magpie = MagpieTts::new(&runtime, "magpie")?;
    println!(
        "magpie loaded in {:.1}s: {} voices @ {}Hz, default {:?}",
        t.elapsed().as_secs_f32(),
        magpie.voices().len(),
        magpie.sample_rate(),
        magpie.default_voice()
    );

    let t = Instant::now();
    let pocket = PocketTts::new()?;
    println!(
        "pocket loaded in {:.1}s: {} voices @ {}Hz",
        t.elapsed().as_secs_f32(),
        pocket.voices().len(),
        pocket.sample_rate()
    );

    for tts in [&magpie as &dyn TextToSpeech, &pocket] {
        let name = tts.info().id;
        let t = Instant::now();
        let mut first = None;
        let mut audio = Vec::new();
        tts.synthesize(TEXT, &tts.default_voice(), &mut |chunk| {
            first.get_or_insert(t.elapsed());
            audio.extend_from_slice(chunk);
            true
        })?;
        let elapsed = t.elapsed().as_secs_f32();
        let seconds = audio.len() as f32 / tts.sample_rate() as f32;
        println!(
            "{name}: {seconds:.1}s audio in {elapsed:.1}s (RTF {:.2}), first audio {:.0}ms",
            elapsed / seconds,
            first.unwrap_or_default().as_millis()
        );
        std::fs::write(
            format!("/tmp/memo-smoke-{name}.wav"),
            memo_audio::encode::wav(&audio, tts.sample_rate())?,
        )?;

        let t = Instant::now();
        let offline = stt.transcribe(&audio, tts.sample_rate())?;
        println!(
            "  stt offline ({:.2}s): {offline}",
            t.elapsed().as_secs_f32()
        );

        let mut live = stt.start_live(tts.sample_rate())?;
        let (mut pos, mut prev, mut non_append) = (0, String::new(), 0);
        let mut step = 160;
        while pos < audio.len() {
            let end = (pos + step).min(audio.len());
            let text = live.feed(&audio[pos..end])?;
            if !text.starts_with(&prev) {
                non_append += 1;
            }
            prev = text;
            pos = end;
            step = 160 + (step * 7919) % 3_800;
        }
        let t = Instant::now();
        let final_text = live.finish()?;
        println!(
            "  stt live: final {:.0}ms after finish, non-append updates {non_append}: {final_text}",
            t.elapsed().as_secs_f32() * 1000.0
        );
    }
    Ok(())
}
