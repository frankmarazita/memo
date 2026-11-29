//! End-to-end check of a running memo server: every HTTP, WebSocket and Wyoming flow.
//!
//!     cargo run --release -p memo --example e2e -- http://localhost:8000 [wyoming-host:port]
//!
//! The Wyoming address defaults to the HTTP host on port 10300.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use memo_wyoming::{Event, read_event, write_event};
use reqwest::multipart::{Form, Part};
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tokio::io::BufReader;
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;

const TEXT: &str = "Turn on the kitchen lights. It is twenty two degrees inside.";
const EXPECTED_WORD: &str = "kitchen";

#[derive(Default)]
struct Report {
    passed: usize,
    failed: usize,
    skipped: usize,
}

impl Report {
    fn check(&mut self, name: &str, ok: bool, detail: impl AsRef<str>) {
        let detail = detail.as_ref();
        let suffix = if detail.is_empty() {
            String::new()
        } else {
            format!("  [{detail}]")
        };
        if ok {
            self.passed += 1;
            println!("PASS {name}{suffix}");
        } else {
            self.failed += 1;
            println!("FAIL {name}{suffix}");
        }
    }

    fn skip(&mut self, name: &str, why: &str) {
        self.skipped += 1;
        println!("SKIP {name}  [{why}]");
    }
}

/// A clip of speech, as returned by `POST /tts`.
struct Speech {
    wav: Vec<u8>,
    pcm: Vec<f32>,
    rate: u32,
}

impl Speech {
    fn seconds(&self) -> f32 {
        self.pcm.len() as f32 / self.rate as f32
    }

    fn pcm16(&self) -> Vec<u8> {
        memo_core::pcm::f32_to_i16le(&self.pcm)
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let base = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "http://localhost:8000".into());
    let base = base.trim_end_matches('/').to_owned();
    let host = url::Url::parse(&base)?
        .host_str()
        .context("URL has no host")?
        .to_owned();
    let wyoming = std::env::args()
        .nth(2)
        .unwrap_or_else(|| format!("{host}:10300"));
    let http = Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;
    let mut report = Report::default();

    let speech = http_checks(&http, &base, &mut report).await?;
    websocket_checks(&base, &speech, &mut report).await?;
    wyoming_checks(&wyoming, &speech, &mut report).await?;

    println!(
        "\n{} passed, {} failed, {} skipped",
        report.passed, report.failed, report.skipped
    );
    anyhow::ensure!(report.failed == 0, "{} checks failed", report.failed);
    Ok(())
}

async fn http_checks(http: &Client, base: &str, report: &mut Report) -> Result<Speech> {
    let health: Value = http
        .get(format!("{base}/health"))
        .send()
        .await?
        .json()
        .await?;
    report.check(
        "GET /health",
        health == json!({"status": "ok", "models": {"stt": true, "tts": true}}),
        health.to_string(),
    );
    let page = http.get(format!("{base}/")).send().await?.text().await?;
    report.check(
        "GET / playground",
        page.to_lowercase().contains("<html"),
        "",
    );

    let started = Instant::now();
    let response = http
        .post(format!("{base}/tts"))
        .json(&json!({"text": TEXT}))
        .send()
        .await?;
    let is_wav = response.headers()["content-type"] == "audio/wav";
    let wav = response.bytes().await?.to_vec();
    let (pcm, rate) = memo_audio::decode(&wav, Some("wav")).context("decoding /tts output")?;
    let speech = Speech { wav, pcm, rate };
    report.check(
        "POST /tts",
        is_wav && speech.seconds() > 1.5,
        format!(
            "{:.1}s @ {rate}Hz in {:.1}s",
            speech.seconds(),
            started.elapsed().as_secs_f32()
        ),
    );

    // Separate generations vary in length, so only require that 1.5x is clearly faster.
    let fast = http
        .post(format!("{base}/tts"))
        .json(&json!({"text": TEXT, "speed": 1.5}))
        .send()
        .await?;
    let (fast_pcm, fast_rate) = memo_audio::decode(&fast.bytes().await?, Some("wav"))?;
    let ratio = fast_pcm.len() as f32 / fast_rate as f32 / speech.seconds();
    report.check(
        "POST /tts speed 1.5",
        (0.45..0.9).contains(&ratio),
        format!("{ratio:.2}x the length"),
    );

    let bad_voice = http
        .post(format!("{base}/tts"))
        .json(&json!({"text": "hi", "voice": "nobody"}))
        .send()
        .await?;
    report.check(
        "POST /tts unknown voice -> 400",
        bad_voice.status() == StatusCode::BAD_REQUEST,
        "",
    );

    let transcript: Value = http
        .post(format!("{base}/stt"))
        .multipart(upload(&speech.wav))
        .send()
        .await?
        .json()
        .await?;
    let text = transcript["text"].as_str().unwrap_or_default();
    report.check(
        "POST /stt",
        text.to_lowercase().contains(EXPECTED_WORD),
        text,
    );

    let garbage = http
        .post(format!("{base}/stt"))
        .multipart(upload(b"not audio"))
        .send()
        .await?;
    let status = garbage.status();
    let body: Value = garbage.json().await?;
    report.check(
        "POST /stt garbage -> 400",
        status == StatusCode::BAD_REQUEST
            && body == json!({"detail": "Could not decode the uploaded audio file."}),
        body.to_string(),
    );

    openai_checks(http, base, &speech, report).await?;
    Ok(speech)
}

async fn openai_checks(
    http: &Client,
    base: &str,
    speech: &Speech,
    report: &mut Report,
) -> Result<()> {
    let models: Value = http
        .get(format!("{base}/v1/models"))
        .send()
        .await?
        .json()
        .await?;
    let ids: Vec<&str> = models["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["id"].as_str())
        .collect();
    report.check("GET /v1/models", ids.len() == 2, ids.join(", "));

    for (format, media) in [
        ("mp3", "audio/mpeg"),
        ("flac", "audio/flac"),
        ("wav", "audio/wav"),
        ("pcm", "audio/pcm"),
        ("opus", "audio/ogg"),
    ] {
        let name = format!("POST /v1/audio/speech {format}");
        let body = json!({"model": "tts-1", "input": "Hello there.", "voice": "nova", "response_format": format});
        let response = http
            .post(format!("{base}/v1/audio/speech"))
            .json(&body)
            .send()
            .await?;
        if response.status() == StatusCode::NOT_IMPLEMENTED {
            report.skip(&name, "server has no ffmpeg");
            continue;
        }
        let type_ok = response.status().is_success() && response.headers()["content-type"] == media;
        let audio = response.bytes().await?;
        let playable = format == "pcm"
            || memo_audio::decode(&audio, Some(format)).is_ok_and(|(pcm, _)| !pcm.is_empty());
        report.check(
            &name,
            type_ok && playable && audio.len() > 100,
            format!("{} bytes", audio.len()),
        );
    }

    let default = http
        .post(format!("{base}/v1/audio/speech"))
        .json(&json!({"input": "hi"}))
        .send()
        .await?;
    report.check(
        "speech defaults to mp3",
        default.headers()["content-type"] == "audio/mpeg",
        "",
    );

    for (body, param) in [
        (json!({"input": ""}), "input"),
        (json!({"input": "hi", "voice": "nobody"}), "voice"),
        (
            json!({"input": "hi", "response_format": "aac"}),
            "response_format",
        ),
        (json!({"input": "hi", "speed": 9}), "speed"),
    ] {
        let response = http
            .post(format!("{base}/v1/audio/speech"))
            .json(&body)
            .send()
            .await?;
        let status = response.status();
        let error: Value = response.json().await?;
        report.check(
            &format!("speech rejects bad {param}"),
            status == StatusCode::BAD_REQUEST && error["error"]["param"] == param,
            "",
        );
    }

    for format in ["json", "text", "verbose_json"] {
        let form = upload(&speech.wav)
            .text("model", "whisper-1")
            .text("response_format", format);
        let response = http
            .post(format!("{base}/v1/audio/transcriptions"))
            .multipart(form)
            .send()
            .await?;
        let ok = response.status().is_success();
        let body = response.text().await?;
        let text = if format == "text" {
            body.clone()
        } else {
            serde_json::from_str::<Value>(&body)?["text"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };
        report.check(
            &format!("POST /v1/audio/transcriptions {format}"),
            ok && text.to_lowercase().contains(EXPECTED_WORD),
            text,
        );
    }
    let srt = upload(&speech.wav).text("response_format", "srt");
    let response = http
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(srt)
        .send()
        .await?;
    report.check(
        "transcriptions rejects srt",
        response.status() == StatusCode::BAD_REQUEST,
        "",
    );
    let response = http
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(upload(b"junk"))
        .send()
        .await?;
    report.check(
        "transcriptions rejects garbage",
        response.status() == StatusCode::BAD_REQUEST,
        "",
    );
    Ok(())
}

async fn websocket_checks(base: &str, speech: &Speech, report: &mut Report) -> Result<()> {
    let ws_base = base.replacen("http", "ws", 1);

    // Stream the clip at its own rate, paced like a live microphone.
    let (mut live, _) = tokio_tungstenite::connect_async(format!("{ws_base}/stt/live")).await?;
    live.send(Message::text(
        json!({"sample_rate": speech.rate}).to_string(),
    ))
    .await?;
    let pcm16 = speech.pcm16();
    let frame_bytes = (speech.rate as usize / 50) * 2;
    let started = Instant::now();
    let (mut sink, mut stream) = live.split();
    let sender = tokio::spawn(async move {
        for (i, frame) in pcm16.chunks(frame_bytes).enumerate() {
            sink.send(Message::binary(frame.to_vec())).await?;
            let due = started + Duration::from_millis(20 * (i as u64 + 1));
            tokio::time::sleep_until(due.into()).await;
        }
        sink.send(Message::text("done")).await?;
        Ok::<_, anyhow::Error>(Instant::now())
    });
    let (mut partials, mut revisions, mut previous, mut final_text) = (0, 0, String::new(), None);
    while let Some(message) = stream.next().await {
        let Message::Text(text) = message? else {
            continue;
        };
        let event: Value = serde_json::from_str(&text)?;
        let text = event["text"].as_str().unwrap_or_default().to_owned();
        match event["type"].as_str() {
            Some("partial") => {
                partials += 1;
                revisions += usize::from(!text.starts_with(&previous));
                previous = text;
            }
            Some("final") => {
                final_text = Some(text);
                break;
            }
            _ => {}
        }
    }
    let done_at = sender.await??;
    let final_text = final_text.unwrap_or_default();
    report.check(
        "WS /stt/live",
        final_text.to_lowercase().contains(EXPECTED_WORD) && partials > 3 && revisions == 0,
        format!(
            "{partials} partials, final {}ms after done",
            done_at.elapsed().as_millis()
        ),
    );

    let (mut live, _) = tokio_tungstenite::connect_async(format!("{ws_base}/stt/live")).await?;
    live.send(Message::binary(vec![0u8])).await?;
    let reply = next_json(&mut live).await?;
    report.check(
        "WS /stt/live odd frame -> error",
        reply == json!({"type": "error", "message": "frames must be PCM16"}),
        "",
    );

    let (mut tts, _) = tokio_tungstenite::connect_async(format!("{ws_base}/tts/stream")).await?;
    tts.send(Message::text(json!({"text": TEXT}).to_string()))
        .await?;
    let start = next_json(&mut tts).await?;
    let sent = Instant::now();
    let (mut chunks, mut bytes, mut first_chunk) = (0, 0, None);
    while let Some(message) = tts.next().await {
        match message? {
            Message::Binary(data) => {
                chunks += 1;
                bytes += data.len();
                first_chunk.get_or_insert(sent.elapsed());
            }
            Message::Text(text) if serde_json::from_str::<Value>(&text)?["event"] == "end" => break,
            _ => {}
        }
    }
    let rate = start["sample_rate"].as_u64().unwrap_or(1) as f32;
    report.check(
        "WS /tts/stream",
        start["event"] == "start" && chunks > 0 && bytes % 4 == 0,
        format!(
            "{chunks} chunks, {:.1}s, first chunk {}ms",
            bytes as f32 / 4.0 / rate,
            first_chunk.unwrap_or_default().as_millis()
        ),
    );
    Ok(())
}

async fn wyoming_checks(address: &str, speech: &Speech, report: &mut Report) -> Result<()> {
    let mut client = Wyoming::connect(address).await?;
    client.send(Event::new("describe", Value::Null)).await?;
    let info = client.recv().await?;
    let voices = info.data["tts"][0]["voices"].as_array().map_or(0, Vec::len);
    report.check(
        "wyoming describe",
        info.kind == "info"
            && voices > 0
            && info.data["tts"][0]["supports_synthesize_streaming"] == true,
        format!("{voices} voices"),
    );
    let voice = info.data["tts"][0]["voices"][0]["name"]
        .as_str()
        .unwrap_or("alba")
        .to_owned();

    // Speech-to-text, paced like Home Assistant streaming a microphone.
    let mut client = Wyoming::connect(address).await?;
    let format = json!({"rate": speech.rate, "width": 2, "channels": 1});
    client
        .send(Event::new("transcribe", json!({"language": "en"})))
        .await?;
    client
        .send(Event::new("audio-start", format.clone()))
        .await?;
    let started = Instant::now();
    let pcm16 = speech.pcm16();
    for (i, chunk) in pcm16.chunks(2048).enumerate() {
        client
            .send(Event::new("audio-chunk", format.clone()).with_payload(chunk.to_vec()))
            .await?;
        let due = started + Duration::from_secs_f32((i + 1) as f32 * 1024.0 / speech.rate as f32);
        tokio::time::sleep_until(due.into()).await;
    }
    let stopped = Instant::now();
    client.send(Event::new("audio-stop", Value::Null)).await?;
    let transcript = client.recv().await?;
    let text = transcript.str("text").unwrap_or_default();
    report.check(
        "wyoming stt",
        transcript.kind == "transcript" && text.to_lowercase().contains(EXPECTED_WORD),
        format!("{}ms after stop: {text}", stopped.elapsed().as_millis()),
    );

    let mut client = Wyoming::connect(address).await?;
    client
        .send(Event::new(
            "synthesize",
            json!({"text": "Lights on.", "voice": {"name": voice}}),
        ))
        .await?;
    let events = client.until("audio-stop").await?;
    let chunks = events.iter().filter(|e| e.kind == "audio-chunk").count();
    report.check(
        "wyoming tts",
        events[0].kind == "audio-start" && chunks > 0,
        format!("{chunks} chunks"),
    );

    let mut client = Wyoming::connect(address).await?;
    client
        .send(Event::new("synthesize-start", Value::Null))
        .await?;
    for part in ["Hello there. How ", "are you? I am", " fine"] {
        client
            .send(Event::new("synthesize-chunk", json!({"text": part})))
            .await?;
    }
    client
        .send(Event::new(
            "synthesize",
            json!({"text": "Hello there. How are you? I am fine"}),
        ))
        .await?;
    client
        .send(Event::new("synthesize-stop", Value::Null))
        .await?;
    let events = client.until("synthesize-stopped").await?;
    let kinds: Vec<&str> = events.iter().map(|e| e.kind.as_str()).collect();
    let starts = kinds.iter().filter(|k| **k == "audio-start").count();
    report.check(
        "wyoming streaming tts",
        starts == 1 && kinds.ends_with(&["audio-stop", "synthesize-stopped"]),
        format!(
            "{} chunks",
            kinds.iter().filter(|k| **k == "audio-chunk").count()
        ),
    );
    Ok(())
}

fn upload(bytes: &[u8]) -> Form {
    Form::new().part("file", Part::bytes(bytes.to_vec()).file_name("clip.wav"))
}

async fn next_json<S>(socket: &mut S) -> Result<Value>
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    while let Some(message) = socket.next().await {
        if let Message::Text(text) = message? {
            return Ok(serde_json::from_str(&text)?);
        }
    }
    anyhow::bail!("connection closed")
}

struct Wyoming {
    reader: BufReader<tokio::net::tcp::OwnedReadHalf>,
    writer: tokio::net::tcp::OwnedWriteHalf,
}

impl Wyoming {
    async fn connect(address: &str) -> Result<Self> {
        let stream = TcpStream::connect(address)
            .await
            .with_context(|| format!("connecting to Wyoming at {address}"))?;
        let (reader, writer) = stream.into_split();
        Ok(Self {
            reader: BufReader::new(reader),
            writer,
        })
    }

    async fn send(&mut self, event: Event) -> Result<()> {
        write_event(&mut self.writer, &event).await
    }

    async fn recv(&mut self) -> Result<Event> {
        read_event(&mut self.reader)
            .await?
            .context("Wyoming connection closed")
    }

    async fn until(&mut self, kind: &str) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        loop {
            let event = self.recv().await?;
            let done = event.kind == kind;
            events.push(event);
            if done {
                return Ok(events);
            }
        }
    }
}
