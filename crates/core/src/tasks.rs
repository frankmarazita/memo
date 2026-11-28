//! Running blocking engine work from async code.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use tokio::sync::mpsc;

use crate::{Engines, synthesis};

/// Run blocking engine work off the async runtime.
pub async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| anyhow!("engine task failed: {e}"))?
}

/// Synthesize on a blocking thread, streaming chunks as they're generated.
/// Dropping the receiver stops generation.
pub fn synthesize_stream(
    engines: Arc<Engines>,
    text: String,
    voice: String,
    speed: f32,
) -> mpsc::Receiver<Result<Vec<f32>>> {
    let (tx, rx) = mpsc::channel(32);
    tokio::task::spawn_blocking(move || {
        let result = engines.tts.get().and_then(|tts| {
            synthesis::synthesize(tts.as_ref(), &text, &voice, speed, &mut |chunk| {
                tx.blocking_send(Ok(chunk.to_vec())).is_ok()
            })
        });
        if let Err(e) = result {
            let _ = tx.blocking_send(Err(e));
        }
    });
    rx
}
