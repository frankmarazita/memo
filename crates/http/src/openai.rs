//! OpenAI-compatible audio API: /v1/audio/transcriptions, /v1/audio/speech, /v1/models.
//!
//! The `model` field is accepted but ignored. OpenAI voice names (alloy, echo,
//! ...) map to the default voice; engine voice names select that voice.

use axum::Router;
use axum::extract::{Multipart, State};
use axum::http::header;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use memo_audio::Format;
use memo_core::synthesis::synthesize_all;
use memo_core::tasks::blocking;
use serde_json::{Value, json};

use crate::AppState;
use crate::error::OpenAiError;
use crate::upload::{self, TranscribeError, Upload};

const OPENAI_VOICES: [&str; 11] = [
    "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse",
];
const TRANSCRIPTION_FORMATS: [&str; 3] = ["json", "text", "verbose_json"];
const MAX_INPUT_CHARS: usize = 4096;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/models", get(models))
        .route("/audio/transcriptions", post(transcriptions))
        .route("/audio/speech", post(speech))
}

async fn models(State(state): State<AppState>) -> Result<Json<Value>, OpenAiError> {
    let engines = state.engines.clone();
    let (stt, tts) =
        blocking(move || Ok((engines.stt.get()?.info().id, engines.tts.get()?.info().id))).await?;
    let data: Vec<Value> = [stt, tts]
        .into_iter()
        .map(|id| json!({"id": id, "object": "model", "created": 0, "owned_by": "memo"}))
        .collect();
    Ok(Json(json!({"object": "list", "data": data})))
}

async fn transcriptions(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Response, OpenAiError> {
    let upload = Upload::read(multipart)
        .await
        .map_err(|e| OpenAiError::invalid(e, "file"))?;
    let format = upload.field("response_format").unwrap_or("json").to_owned();
    if !TRANSCRIPTION_FORMATS.contains(&format.as_str()) {
        return Err(OpenAiError::invalid(
            format!("response_format must be one of {TRANSCRIPTION_FORMATS:?}"),
            "response_format",
        ));
    }
    let language = upload.field("language").map(str::to_owned);
    let (bytes, extension) = upload
        .file
        .ok_or_else(|| OpenAiError::invalid("file is required", "file"))?;
    let (text, duration) = match upload::transcribe(&state, bytes, extension).await {
        Ok(result) => result,
        Err(TranscribeError::Undecodable) => {
            return Err(OpenAiError::invalid(
                "Could not decode the uploaded audio file.",
                "file",
            ));
        }
        Err(TranscribeError::Engine(e)) => return Err(e.into()),
    };
    Ok(match format.as_str() {
        "text" => text.into_response(),
        "verbose_json" => Json(json!({
            "task": "transcribe", "language": language, "duration": duration, "text": text, "segments": [],
        }))
        .into_response(),
        _ => Json(json!({"text": text})).into_response(),
    })
}

async fn speech(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Result<Response, OpenAiError> {
    let input = body
        .get("input")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if input.is_empty() || input.chars().count() > MAX_INPUT_CHARS {
        return Err(OpenAiError::invalid(
            format!("input must be 1-{MAX_INPUT_CHARS} characters"),
            "input",
        ));
    }
    let format_name = body
        .get("response_format")
        .and_then(Value::as_str)
        .unwrap_or("mp3");
    let format = Format::parse(format_name).ok_or_else(|| {
        OpenAiError::invalid(
            "response_format must be mp3, opus, flac, wav or pcm",
            "response_format",
        )
    })?;
    let speed = match body.get("speed") {
        None => 1.0,
        Some(v) => v
            .as_f64()
            .filter(|s| (0.25..=4.0).contains(s))
            .ok_or_else(|| {
                OpenAiError::invalid("speed must be a number from 0.25 to 4.0", "speed")
            })? as f32,
    };

    let engines = state.engines.clone();
    let tts = blocking(move || engines.tts.get()).await?;
    let requested = body.get("voice").and_then(Value::as_str).unwrap_or("alloy");
    let voices = tts.voices();
    let voice = if OPENAI_VOICES.contains(&requested) {
        tts.default_voice()
    } else if voices.iter().any(|v| v == requested) {
        requested.to_owned()
    } else {
        return Err(OpenAiError::invalid(
            format!("Unknown voice '{requested}'. Available: {voices:?}"),
            "voice",
        ));
    };

    let audio = blocking(move || {
        let pcm = synthesize_all(tts.as_ref(), &input, &voice, speed)?;
        memo_audio::encode(&pcm, tts.sample_rate(), format)
    })
    .await?;
    Ok(([(header::CONTENT_TYPE, format.media_type())], audio).into_response())
}
