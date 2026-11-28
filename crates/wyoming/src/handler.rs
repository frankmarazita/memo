use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use memo_core::pcm::{f32_to_i16le, i16le_to_mono_f32};
use memo_core::tasks::{blocking, synthesize_stream};
use memo_core::text::SentenceBuffer;
use memo_core::{Engines, LiveTranscription};
use serde_json::{Value, json};
use tokio::io::{BufReader, BufWriter};
use tokio::net::TcpStream;
use tokio::net::tcp::OwnedWriteHalf;

use crate::info::info;
use crate::protocol::{Event, read_event, write_event};

const TTS_CHUNK_SAMPLES: usize = 4096;

struct Live {
    session: Box<dyn LiveTranscription>,
    samples: usize,
    rate: u32,
}

struct Handler {
    engines: Arc<Engines>,
    writer: BufWriter<OwnedWriteHalf>,
    live: Option<Live>,
    audio_rate: Option<u32>,
    stream: Option<(SentenceBuffer, Option<String>)>,
}

pub async fn run(stream: TcpStream, engines: Arc<Engines>) -> Result<()> {
    let (reader, writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut handler = Handler {
        engines,
        writer: BufWriter::new(writer),
        live: None,
        audio_rate: None,
        stream: None,
    };
    while let Some(event) = read_event(&mut reader).await? {
        let kind = event.kind.clone();
        match handler.handle(event).await {
            Ok(true) => {}
            Ok(false) => return Ok(()),
            Err(e) => return Err(e.context(format!("handling {kind}"))),
        }
    }
    Ok(())
}

impl Handler {
    /// Returns false to close the connection.
    async fn handle(&mut self, event: Event) -> Result<bool> {
        match event.kind.as_str() {
            "describe" => {
                let engines = self.engines.clone();
                let body = blocking(move || {
                    let (stt, tts) = (engines.stt.get()?, engines.tts.get()?);
                    Ok(info(&stt.info(), &tts.info(), &tts.voices()))
                })
                .await?;
                self.send(Event::new("info", body)).await?;
            }
            "transcribe" | "audio-start" => self.live = None,
            "audio-chunk" => self.audio_chunk(event).await?,
            "audio-stop" => {
                let started = Instant::now();
                let (text, seconds) = match self.live.take() {
                    Some(mut live) => {
                        let seconds = live.samples as f32 / live.rate as f32;
                        (blocking(move || live.session.finish()).await?, seconds)
                    }
                    None => (String::new(), 0.0),
                };
                tracing::info!(
                    "stt: {seconds:.1}s audio -> {} chars, {:.0}ms after audio-stop",
                    text.len(),
                    started.elapsed().as_secs_f32() * 1000.0
                );
                self.send(Event::new("transcript", json!({"text": text})))
                    .await?;
                return Ok(false);
            }
            "synthesize" if self.stream.is_some() => {} // compat copy of the text being streamed
            "synthesize" => {
                let text = event.str("text").unwrap_or_default().to_owned();
                tracing::info!("tts: {} chars", text.len());
                let voice = voice_name(&event);
                self.speak(text, voice).await?;
                self.end_audio().await?;
            }
            "synthesize-start" => {
                self.stream = Some((SentenceBuffer::default(), voice_name(&event)))
            }
            "synthesize-chunk" => {
                let text = event.str("text").unwrap_or_default();
                if let Some((buffer, voice)) = self.stream.as_mut() {
                    let (sentences, voice) = (buffer.add(text), voice.clone());
                    for sentence in sentences {
                        self.speak(sentence, voice.clone()).await?;
                    }
                }
            }
            "synthesize-stop" => {
                if let Some((mut buffer, voice)) = self.stream.take() {
                    tracing::info!("tts: streamed request finished");
                    let rest = buffer.flush();
                    if !rest.is_empty() {
                        self.speak(rest, voice).await?;
                    }
                    self.end_audio().await?;
                    self.send(Event::new("synthesize-stopped", Value::Null))
                        .await?;
                }
            }
            _ => {}
        }
        Ok(true)
    }

    async fn audio_chunk(&mut self, event: Event) -> Result<()> {
        let rate = event.int("rate").unwrap_or(16_000) as u32;
        let width = event.int("width").unwrap_or(2);
        let channels = event.int("channels").unwrap_or(1).max(1) as usize;
        anyhow::ensure!(width == 2, "unsupported sample width {width}");
        let mut live = match self.live.take() {
            Some(live) => live,
            None => {
                let engines = self.engines.clone();
                let session = blocking(move || engines.stt.get()?.start_live(rate)).await?;
                Live {
                    session,
                    samples: 0,
                    rate,
                }
            }
        };
        let pcm = i16le_to_mono_f32(&event.payload, channels);
        live.samples += pcm.len();
        let (live, fed) = blocking(move || {
            let fed = live.session.feed(&pcm).map(drop);
            Ok((live, fed))
        })
        .await?;
        self.live = Some(live);
        fed
    }

    async fn speak(&mut self, text: String, voice: Option<String>) -> Result<()> {
        let engines = self.engines.clone();
        let (voice, rate) = blocking(move || {
            let tts = engines.tts.get()?;
            let voice = voice
                .filter(|v| tts.voices().contains(v))
                .unwrap_or_else(|| tts.default_voice());
            Ok((voice, tts.sample_rate()))
        })
        .await?;
        let mut chunks = synthesize_stream(self.engines.clone(), text, voice, 1.0);
        while let Some(chunk) = chunks.recv().await {
            let chunk = chunk?;
            self.start_audio(rate).await?;
            for piece in chunk.chunks(TTS_CHUNK_SAMPLES) {
                let event = Event::new(
                    "audio-chunk",
                    json!({"rate": rate, "width": 2, "channels": 1}),
                )
                .with_payload(f32_to_i16le(piece));
                self.send(event).await?;
            }
        }
        Ok(())
    }

    async fn start_audio(&mut self, rate: u32) -> Result<()> {
        if self.audio_rate.is_none() {
            self.send(Event::new(
                "audio-start",
                json!({"rate": rate, "width": 2, "channels": 1}),
            ))
            .await?;
            self.audio_rate = Some(rate);
        }
        Ok(())
    }

    async fn end_audio(&mut self) -> Result<()> {
        if self.audio_rate.is_none() {
            let engines = self.engines.clone();
            let rate = blocking(move || Ok(engines.tts.get()?.sample_rate())).await?;
            self.start_audio(rate).await?;
        }
        self.send(Event::new("audio-stop", Value::Null)).await?;
        self.audio_rate = None;
        Ok(())
    }

    async fn send(&mut self, event: Event) -> Result<()> {
        write_event(&mut self.writer, &event).await
    }
}

fn voice_name(event: &Event) -> Option<String> {
    event
        .data
        .get("voice")?
        .get("name")?
        .as_str()
        .map(str::to_owned)
}
