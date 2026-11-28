use std::sync::{Arc, Mutex};

use memo_core::testing::{self, Calls, FAKE_TTS_RATE};
use memo_wyoming::{Event, read_event, serve, write_event};
use serde_json::{Value, json};
use tokio::io::BufReader;
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};

async fn start() -> (u16, Arc<Mutex<Calls>>) {
    let (engines, calls) = testing::engines();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(serve(listener, engines, std::future::pending()));
    (port, calls)
}

struct Client {
    reader: BufReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
}

impl Client {
    async fn connect(port: u16) -> Self {
        let (reader, writer) = TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap()
            .into_split();
        Self {
            reader: BufReader::new(reader),
            writer,
        }
    }

    async fn send(&mut self, event: Event) {
        write_event(&mut self.writer, &event).await.unwrap();
    }

    async fn recv(&mut self) -> Event {
        read_event(&mut self.reader).await.unwrap().expect("event")
    }

    /// Read events until one of `kind`, returning all of them.
    async fn until(&mut self, kind: &str) -> Vec<Event> {
        let mut events = Vec::new();
        loop {
            let event = self.recv().await;
            let done = event.kind == kind;
            events.push(event);
            if done {
                return events;
            }
        }
    }
}

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(|e| e.kind.as_str()).collect()
}

#[tokio::test]
async fn describe_advertises_stt_and_streaming_tts() {
    let (port, _) = start().await;
    let mut client = Client::connect(port).await;
    client.send(Event::new("describe", Value::Null)).await;
    let info = client.recv().await;
    assert_eq!(info.kind, "info");
    assert_eq!(info.data["asr"][0]["models"][0]["name"], "test/fake-stt");
    assert_eq!(info.data["asr"][0]["models"][0]["languages"], json!(["en"]));
    let voices: Vec<&str> = info.data["tts"][0]["voices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["name"].as_str().unwrap())
        .collect();
    assert_eq!(voices, ["alba", "marius"]);
    assert_eq!(info.data["tts"][0]["supports_synthesize_streaming"], true);
}

#[tokio::test]
async fn transcribes_audio_at_its_own_rate() {
    let (port, calls) = start().await;
    let mut client = Client::connect(port).await;
    let format = json!({"rate": 48_000, "width": 2, "channels": 1});
    client
        .send(Event::new("transcribe", json!({"language": "en"})))
        .await;
    client.send(Event::new("audio-start", format.clone())).await;
    client
        .send(Event::new("audio-chunk", format).with_payload(vec![0; 48_000 * 2]))
        .await;
    client.send(Event::new("audio-stop", Value::Null)).await;
    let transcript = client.recv().await;
    assert_eq!(
        (transcript.kind.as_str(), transcript.str("text")),
        ("transcript", Some("hello world"))
    );
    let live = calls.lock().unwrap().live.clone();
    assert_eq!(
        (live[0].rate, live[0].samples, live[0].finished),
        (48_000, 48_000, true)
    );
}

#[tokio::test]
async fn synthesize_streams_audio() {
    let (port, calls) = start().await;
    let mut client = Client::connect(port).await;
    client
        .send(Event::new(
            "synthesize",
            json!({"text": "hi", "voice": {"name": "marius"}}),
        ))
        .await;
    let events = client.until("audio-stop").await;
    assert_eq!(events[0].kind, "audio-start");
    assert_eq!(events[0].int("rate"), Some(u64::from(FAKE_TTS_RATE)));
    let bytes: usize = events
        .iter()
        .filter(|e| e.kind == "audio-chunk")
        .map(|e| e.payload.len())
        .sum();
    assert_eq!(bytes, FAKE_TTS_RATE as usize / 2 * 2);
    assert_eq!(
        calls.lock().unwrap().synthesized,
        [("hi".to_owned(), "marius".to_owned())]
    );
}

#[tokio::test]
async fn streaming_synthesize_speaks_per_sentence() {
    let (port, calls) = start().await;
    let mut client = Client::connect(port).await;
    client
        .send(Event::new(
            "synthesize-start",
            json!({"voice": {"name": "alba"}}),
        ))
        .await;
    for text in ["Hello there. How ", "are you? I am", " fine"] {
        client
            .send(Event::new("synthesize-chunk", json!({"text": text})))
            .await;
    }
    client
        .send(Event::new(
            "synthesize",
            json!({"text": "Hello there. How are you? I am fine"}),
        ))
        .await;
    client
        .send(Event::new("synthesize-stop", Value::Null))
        .await;
    let events = client.until("synthesize-stopped").await;
    let kinds = kinds(&events);
    assert_eq!(kinds[0], "audio-start");
    assert_eq!(
        kinds[kinds.len() - 2..],
        ["audio-stop", "synthesize-stopped"]
    );
    assert_eq!(
        (
            kinds.iter().filter(|k| **k == "audio-start").count(),
            kinds.iter().filter(|k| **k == "audio-stop").count()
        ),
        (1, 1)
    );
    let spoken: Vec<String> = calls
        .lock()
        .unwrap()
        .synthesized
        .iter()
        .map(|(text, _)| text.clone())
        .collect();
    assert_eq!(spoken, ["Hello there.", "How are you?", "I am fine"]);
}
