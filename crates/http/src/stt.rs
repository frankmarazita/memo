//! `POST /stt` (file upload) and `WS /stt/live` (live streaming).

use axum::Router;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Multipart, State};
use axum::response::{Json, Response};
use axum::routing::{any, post};
use memo_core::LiveTranscription;
use memo_core::pcm::i16le_to_f32;
use memo_core::tasks::blocking;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::upload::{self, TranscribeError, Upload};
use crate::{AppState, log_session_end};

const DEFAULT_RATE: u32 = 16_000;
const RATES: std::ops::RangeInclusive<u32> = 8_000..=96_000;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/stt", post(transcribe))
        .route("/stt/live", any(live))
}

async fn transcribe(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Json<Value>, ApiError> {
    let upload = Upload::read(multipart)
        .await
        .map_err(ApiError::BadRequest)?;
    let (bytes, extension) = upload
        .file
        .ok_or_else(|| ApiError::BadRequest("missing file".into()))?;
    match upload::transcribe(&state, bytes, extension).await {
        Ok((text, _)) => Ok(Json(json!({"text": text}))),
        Err(TranscribeError::Undecodable) => Err(ApiError::BadRequest(
            "Could not decode the uploaded audio file.".into(),
        )),
        Err(TranscribeError::Engine(e)) => Err(e.into()),
    }
}

/// Live transcription.
///
/// - Optional first text frame `{"sample_rate": 48000}` (8-96 kHz, default 16 kHz).
/// - Binary frames: mono PCM16 little-endian.
/// - Server sends `{"type": "partial", "text"}` as the transcript grows; it's
///   append-only, each partial extends the previous one.
/// - Text `"done"`: the server flushes, sends `{"type": "final", "text"}` and closes.
/// - `{"type": "error", "message"}` precedes an abnormal close.
async fn live(State(state): State<AppState>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| async move {
        if let Err(e) = run_live(state, socket).await {
            log_session_end("live transcription ended", &e);
        }
    })
}

async fn run_live(state: AppState, mut ws: WebSocket) -> anyhow::Result<()> {
    let mut rate = DEFAULT_RATE;
    let mut session: Option<Box<dyn LiveTranscription>> = None;
    let mut samples = 0usize;
    let mut sent = String::new();

    while let Some(message) = ws.recv().await {
        match message? {
            Message::Binary(data) => {
                if data.len() % 2 != 0 {
                    return fail(&mut ws, 1003, "frames must be PCM16").await;
                }
                samples += data.len() / 2;
                if samples as f32 > state.max_live_seconds * rate as f32 {
                    return fail(&mut ws, 1009, "stream too long").await;
                }
                let mut live = match session.take() {
                    Some(live) => live,
                    None => {
                        let engines = state.engines.clone();
                        blocking(move || engines.stt.get()?.start_live(rate)).await?
                    }
                };
                let pcm = i16le_to_f32(&data);
                let (live, text) = blocking(move || {
                    let text = live.feed(&pcm);
                    Ok((live, text))
                })
                .await?;
                session = Some(live);
                let text = text?;
                if text != sent {
                    ws.send(Message::Text(
                        json!({"type": "partial", "text": text}).to_string().into(),
                    ))
                    .await?;
                    sent = text;
                }
            }
            Message::Text(text) if text.as_str() == "done" => {
                let final_text = match session.take() {
                    Some(mut live) => blocking(move || live.finish()).await?,
                    None => String::new(),
                };
                ws.send(Message::Text(
                    json!({"type": "final", "text": final_text})
                        .to_string()
                        .into(),
                ))
                .await?;
                ws.send(Message::Close(None)).await?;
                return Ok(());
            }
            Message::Text(text) if session.is_none() => {
                let requested = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| v.get("sample_rate")?.as_u64())
                    .and_then(|r| u32::try_from(r).ok());
                match requested {
                    Some(r) if RATES.contains(&r) => rate = r,
                    _ => return fail(&mut ws, 1003, "invalid sample_rate").await,
                }
            }
            Message::Close(_) => return Ok(()),
            _ => {}
        }
    }
    Ok(())
}

async fn fail(ws: &mut WebSocket, code: u16, message: &str) -> anyhow::Result<()> {
    ws.send(Message::Text(
        json!({"type": "error", "message": message})
            .to_string()
            .into(),
    ))
    .await?;
    ws.send(Message::Close(Some(CloseFrame {
        code,
        reason: message.to_owned().into(),
    })))
    .await?;
    Ok(())
}
