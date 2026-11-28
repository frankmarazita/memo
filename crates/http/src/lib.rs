//! memo's HTTP and WebSocket API.

mod error;
mod openai;
mod stt;
mod tts;
mod upload;

use std::sync::Arc;

use axum::Router;
use axum::extract::{DefaultBodyLimit, State};
use axum::response::{Html, Json};
use axum::routing::get;
use memo_core::Engines;
use serde_json::{Value, json};

const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone)]
pub struct AppState {
    pub engines: Arc<Engines>,
    /// Longest live transcription stream accepted.
    pub max_live_seconds: f32,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .merge(stt::routes())
        .merge(tts::routes())
        .nest("/v1", openai::routes())
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "models": {"stt": state.engines.stt.is_loaded(), "tts": state.engines.tts.is_loaded()},
    }))
}
