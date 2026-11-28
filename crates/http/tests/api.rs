use std::io::Cursor;
use std::sync::{Arc, Mutex};

use futures_util::{SinkExt, StreamExt};
use memo_core::testing::{self, Calls, FAKE_TTS_RATE};
use memo_http::{AppState, router};
use reqwest::multipart::{Form, Part};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

struct Server {
    base: String,
    calls: Arc<Mutex<Calls>>,
}

async fn server() -> Server {
    server_with(300.0).await
}

async fn server_with(max_live_seconds: f32) -> Server {
    let (engines, calls) = testing::engines();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(
        axum::serve(
            listener,
            router(AppState {
                engines,
                max_live_seconds,
            }),
        )
        .into_future(),
    );
    Server { base, calls }
}

impl Server {
    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.base)
    }

    async fn ws(
        &self,
        path: &str,
    ) -> tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>
    {
        tokio_tungstenite::connect_async(format!("ws://{}{path}", self.base))
            .await
            .unwrap()
            .0
    }
}

fn wav(samples: usize, rate: u32) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut out = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut out, spec).unwrap();
    for _ in 0..samples {
        writer.write_sample(0i16).unwrap();
    }
    writer.finalize().unwrap();
    out.into_inner()
}

fn upload(bytes: Vec<u8>) -> Form {
    Form::new().part("file", Part::bytes(bytes).file_name("clip.wav"))
}

fn pcm16(samples: usize) -> Vec<u8> {
    vec![0; samples * 2]
}

async fn json_msg(
    ws: &mut (impl StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin),
) -> Value {
    loop {
        match ws.next().await.expect("message").unwrap() {
            Message::Text(text) => return serde_json::from_str(&text).unwrap(),
            Message::Close(frame) => panic!("closed: {frame:?}"),
            _ => {}
        }
    }
}

#[tokio::test]
async fn health_reports_lazy_models() {
    let s = server().await;
    let body: Value = reqwest::get(s.url("/health"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        body,
        json!({"status": "ok", "models": {"stt": false, "tts": false}})
    );
}

#[tokio::test]
async fn stt_upload_transcribes_and_rejects_garbage() {
    let s = server().await;
    let client = reqwest::Client::new();
    let ok: Value = client
        .post(s.url("/stt"))
        .multipart(upload(wav(16_000, 16_000)))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ok, json!({"text": "hello world"}));
    assert_eq!(s.calls.lock().unwrap().transcribed, [(16_000, 16_000)]);
    let bad = client
        .post(s.url("/stt"))
        .multipart(upload(b"not audio".to_vec()))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
    assert_eq!(
        bad.json::<Value>().await.unwrap(),
        json!({"detail": "Could not decode the uploaded audio file."})
    );
}

#[tokio::test]
async fn tts_returns_wav_and_rejects_unknown_voice() {
    let s = server().await;
    let client = reqwest::Client::new();
    let r = client
        .post(s.url("/tts"))
        .json(&json!({"text": "hi", "voice": "marius"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.headers()["content-type"], "audio/wav");
    let wav = r.bytes().await.unwrap();
    let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
    assert_eq!(
        (reader.spec().sample_rate, reader.len()),
        (FAKE_TTS_RATE, FAKE_TTS_RATE / 2)
    );
    assert_eq!(
        s.calls.lock().unwrap().synthesized,
        [("hi".to_owned(), "marius".to_owned())]
    );
    let bad = client
        .post(s.url("/tts"))
        .json(&json!({"text": "hi", "voice": "nobody"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
}

#[tokio::test]
async fn models_lists_engine_ids() {
    let s = server().await;
    let body: Value = reqwest::get(s.url("/v1/models"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["fake-stt", "fake-tts"]);
}

#[tokio::test]
async fn speech_formats_voices_and_errors() {
    let s = server().await;
    let client = reqwest::Client::new();
    for (format, media) in [
        ("mp3", "audio/mpeg"),
        ("flac", "audio/flac"),
        ("wav", "audio/wav"),
        ("pcm", "audio/pcm"),
    ] {
        let r = client
            .post(s.url("/v1/audio/speech"))
            .json(&json!({"input": "hi", "response_format": format}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.headers()["content-type"], media, "{format}");
        let bytes = r.bytes().await.unwrap();
        if format == "pcm" {
            assert_eq!(bytes.len(), FAKE_TTS_RATE as usize);
        } else {
            assert!(memo_audio_len(&bytes, format) > 0, "{format}");
        }
    }
    client
        .post(s.url("/v1/audio/speech"))
        .json(&json!({"input": "a", "voice": "nova"}))
        .send()
        .await
        .unwrap();
    client
        .post(s.url("/v1/audio/speech"))
        .json(&json!({"input": "b", "voice": "marius"}))
        .send()
        .await
        .unwrap();
    let synthesized = s.calls.lock().unwrap().synthesized.clone();
    assert_eq!(
        synthesized[synthesized.len() - 2..],
        [
            ("a".to_owned(), "alba".to_owned()),
            ("b".to_owned(), "marius".to_owned())
        ]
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
        let r = client
            .post(s.url("/v1/audio/speech"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 400, "{param}");
        assert_eq!(r.json::<Value>().await.unwrap()["error"]["param"], param);
    }
}

fn memo_audio_len(bytes: &[u8], format: &str) -> usize {
    memo_audio::decode(bytes, Some(format))
        .map(|(pcm, _)| pcm.len())
        .unwrap_or(0)
}

#[tokio::test]
async fn transcription_formats() {
    let s = server().await;
    let client = reqwest::Client::new();
    let post = |format: &str| {
        let form = upload(wav(16_000, 16_000))
            .text("model", "whisper-1")
            .text("response_format", format.to_owned());
        client
            .post(s.url("/v1/audio/transcriptions"))
            .multipart(form)
            .send()
    };
    assert_eq!(
        post("json").await.unwrap().json::<Value>().await.unwrap(),
        json!({"text": "hello world"})
    );
    assert_eq!(
        post("text").await.unwrap().text().await.unwrap(),
        "hello world"
    );
    let verbose: Value = post("verbose_json").await.unwrap().json().await.unwrap();
    assert_eq!(verbose["duration"], 1.0);
    let bad = post("srt").await.unwrap();
    assert_eq!(bad.status(), 400);
    assert_eq!(
        bad.json::<Value>().await.unwrap()["error"]["param"],
        "response_format"
    );
}

#[tokio::test]
async fn live_pushes_partials_then_final() {
    let s = server().await;
    let mut ws = s.ws("/stt/live").await;
    ws.send(Message::binary(pcm16(800))).await.unwrap();
    ws.send(Message::binary(pcm16(800))).await.unwrap();
    assert_eq!(
        json_msg(&mut ws).await,
        json!({"type": "partial", "text": "hello"})
    );
    ws.send(Message::text("done")).await.unwrap();
    assert_eq!(
        json_msg(&mut ws).await,
        json!({"type": "final", "text": "hello world"})
    );
    let live = s.calls.lock().unwrap().live.clone();
    assert_eq!(
        (live.len(), live[0].rate, live[0].samples, live[0].finished),
        (1, 16_000, 1600, true)
    );
}

#[tokio::test]
async fn live_accepts_sample_rate_and_rejects_bad_input() {
    let s = server().await;
    let mut ws = s.ws("/stt/live").await;
    ws.send(Message::text(json!({"sample_rate": 48_000}).to_string()))
        .await
        .unwrap();
    ws.send(Message::binary(pcm16(10))).await.unwrap();
    ws.send(Message::text("done")).await.unwrap();
    assert_eq!(json_msg(&mut ws).await["type"], "final");
    assert_eq!(s.calls.lock().unwrap().live[0].rate, 48_000);

    let mut ws = s.ws("/stt/live").await;
    ws.send(Message::text(json!({"sample_rate": 1}).to_string()))
        .await
        .unwrap();
    assert_eq!(json_msg(&mut ws).await["message"], "invalid sample_rate");

    let mut ws = s.ws("/stt/live").await;
    ws.send(Message::binary(vec![0u8])).await.unwrap();
    assert_eq!(
        json_msg(&mut ws).await,
        json!({"type": "error", "message": "frames must be PCM16"})
    );

    let mut ws = s.ws("/stt/live").await;
    ws.send(Message::text("done")).await.unwrap();
    assert_eq!(
        json_msg(&mut ws).await,
        json!({"type": "final", "text": ""})
    );
}

#[tokio::test]
async fn live_caps_stream_length() {
    let s = server_with(0.1).await;
    let mut ws = s.ws("/stt/live").await;
    ws.send(Message::binary(pcm16(1601))).await.unwrap();
    assert_eq!(
        json_msg(&mut ws).await,
        json!({"type": "error", "message": "stream too long"})
    );
}

#[tokio::test]
async fn tts_stream_sends_start_chunks_end() {
    let s = server().await;
    let mut ws = s.ws("/tts/stream").await;
    ws.send(Message::text(
        json!({"text": "hi", "voice": "alba"}).to_string(),
    ))
    .await
    .unwrap();
    assert_eq!(
        json_msg(&mut ws).await,
        json!({"event": "start", "sample_rate": FAKE_TTS_RATE})
    );
    let mut bytes = 0;
    loop {
        match ws.next().await.unwrap().unwrap() {
            Message::Binary(chunk) => bytes += chunk.len(),
            Message::Text(text) => {
                assert_eq!(
                    serde_json::from_str::<Value>(&text).unwrap(),
                    json!({"event": "end"})
                );
                break;
            }
            _ => {}
        }
    }
    assert_eq!(bytes, FAKE_TTS_RATE as usize / 2 * 4);
}
