//! Fake engines for testing interfaces without models.

use std::sync::{Arc, Mutex};

use anyhow::Result;

use crate::{EngineInfo, Engines, Lazy, LiveTranscription, SpeechToText, TextToSpeech};

pub const FAKE_TTS_RATE: u32 = 24_000;

/// Records what the fakes were asked to do.
#[derive(Default)]
pub struct Calls {
    pub transcribed: Vec<(usize, u32)>,
    pub live: Vec<LiveCall>,
    pub synthesized: Vec<(String, String)>,
}

#[derive(Debug, Clone, Default)]
pub struct LiveCall {
    pub rate: u32,
    pub samples: usize,
    pub finished: bool,
}

pub fn engines() -> (Arc<Engines>, Arc<Mutex<Calls>>) {
    let calls = Arc::new(Mutex::new(Calls::default()));
    let (stt_calls, tts_calls) = (calls.clone(), calls.clone());
    let engines = Engines {
        stt: Lazy::new(move || Ok(Arc::new(FakeStt(stt_calls.clone())) as Arc<dyn SpeechToText>)),
        tts: Lazy::new(move || Ok(Arc::new(FakeTts(tts_calls.clone())) as Arc<dyn TextToSpeech>)),
    };
    (Arc::new(engines), calls)
}

fn info(id: &str) -> EngineInfo {
    EngineInfo {
        id: id.into(),
        model: format!("test/{id}"),
        vendor: "Test".into(),
        url: "https://example.com".into(),
        languages: vec!["en".into()],
    }
}

struct FakeStt(Arc<Mutex<Calls>>);

impl SpeechToText for FakeStt {
    fn info(&self) -> EngineInfo {
        info("fake-stt")
    }

    fn transcribe(&self, pcm: &[f32], sample_rate: u32) -> Result<String> {
        self.0
            .lock()
            .unwrap()
            .transcribed
            .push((pcm.len(), sample_rate));
        Ok("hello world".into())
    }

    fn start_live(&self, sample_rate: u32) -> Result<Box<dyn LiveTranscription>> {
        let mut calls = self.0.lock().unwrap();
        calls.live.push(LiveCall {
            rate: sample_rate,
            ..Default::default()
        });
        let index = calls.live.len() - 1;
        Ok(Box::new(FakeLive {
            calls: self.0.clone(),
            index,
        }))
    }
}

/// Says "hello" once 1600 samples have arrived, "hello world" when finished.
struct FakeLive {
    calls: Arc<Mutex<Calls>>,
    index: usize,
}

impl LiveTranscription for FakeLive {
    fn feed(&mut self, pcm: &[f32]) -> Result<String> {
        let mut calls = self.calls.lock().unwrap();
        let call = &mut calls.live[self.index];
        call.samples += pcm.len();
        Ok(if call.samples >= 1600 {
            "hello".into()
        } else {
            String::new()
        })
    }

    fn finish(&mut self) -> Result<String> {
        self.calls.lock().unwrap().live[self.index].finished = true;
        Ok("hello world".into())
    }
}

/// Half a second of 440 Hz tone, in two chunks.
struct FakeTts(Arc<Mutex<Calls>>);

impl TextToSpeech for FakeTts {
    fn info(&self) -> EngineInfo {
        info("fake-tts")
    }

    fn sample_rate(&self) -> u32 {
        FAKE_TTS_RATE
    }

    fn voices(&self) -> Vec<String> {
        vec!["alba".into(), "marius".into()]
    }

    fn default_voice(&self) -> String {
        "alba".into()
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        self.0
            .lock()
            .unwrap()
            .synthesized
            .push((text.into(), voice.into()));
        let rate = FAKE_TTS_RATE as f32;
        let tone: Vec<f32> = (0..FAKE_TTS_RATE as usize / 2)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate).sin())
            .collect();
        for chunk in tone.chunks(tone.len() / 2) {
            if !sink(chunk) {
                break;
            }
        }
        Ok(())
    }
}
