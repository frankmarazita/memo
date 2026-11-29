//! `POST /tts` (WAV) and `WS /tts/stream` (streamed PCM).

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::{any, post};
use memo_core::synthesis::{resolve_voice, synthesize_all};
use memo_core::tasks::{blocking, synthesize_stream};
use serde::Deserialize;
use serde_json::json;

use crate::error::ApiError;
use crate::{AppState, log_session_end};

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/tts", post(synthesize))
        .route("/tts/stream", any(stream))
}

#[derive(Deserialize)]
struct SynthesizeRequest {
    text: String,
    voice: Option<String>,
    #[serde(default = "normal_speed")]
    speed: f32,
}

fn normal_speed() -> f32 {
    1.0
}

/// Text in, full WAV clip out.
async fn synthesize(
    State(state): State<AppState>,
    Json(req): Json<SynthesizeRequest>,
) -> Result<Response, ApiError> {
    let engines = state.engines.clone();
    let tts = blocking(move || engines.tts.get()).await?;
    let voice = resolve_voice(tts.as_ref(), req.voice.as_deref())
        .map_err(|e| ApiError::BadRequest(e.to_string()))?;
    let wav = blocking(move || {
        let audio = synthesize_all(tts.as_ref(), &req.text, &voice, req.speed)?;
        memo_audio::encode::wav(&audio, tts.sample_rate())
    })
    .await?;
    Ok(([(header::CONTENT_TYPE, "audio/wav")], wav).into_response())
}

/// Send `{"text", "voice"?, "speed"?}`; receive `{"event": "start", "sample_rate"}`,
/// binary float32 PCM chunks, then `{"event": "end"}`. Repeatable.
async fn stream(State(state): State<AppState>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| async move {
        if let Err(e) = run_stream(state, socket).await {
            log_session_end("tts stream ended", &e);
        }
    })
}

async fn run_stream(state: AppState, mut ws: WebSocket) -> anyhow::Result<()> {
    while let Some(message) = ws.recv().await {
        let Message::Text(text) = message? else {
            continue;
        };
        let Ok(req) = serde_json::from_str::<SynthesizeRequest>(&text) else {
            ws.send(Message::Close(Some(CloseFrame {
                code: 1003,
                reason: "expected {text, voice?, speed?}".into(),
            })))
            .await?;
            return Ok(());
        };
        let engines = state.engines.clone();
        let tts = blocking(move || engines.tts.get()).await?;
        let voice = match resolve_voice(tts.as_ref(), req.voice.as_deref()) {
            Ok(voice) => voice,
            Err(e) => {
                ws.send(Message::Close(Some(CloseFrame {
                    code: 1003,
                    reason: e.to_string().into(),
                })))
                .await?;
                return Ok(());
            }
        };
        ws.send(Message::Text(
            json!({"event": "start", "sample_rate": tts.sample_rate()})
                .to_string()
                .into(),
        ))
        .await?;
        let mut chunks = synthesize_stream(state.engines.clone(), req.text, voice, req.speed);
        while let Some(chunk) = chunks.recv().await {
            let bytes: Vec<u8> = chunk?.iter().flat_map(|s| s.to_le_bytes()).collect();
            ws.send(Message::Binary(bytes.into())).await?;
        }
        ws.send(Message::Text(json!({"event": "end"}).to_string().into()))
            .await?;
    }
    Ok(())
}
