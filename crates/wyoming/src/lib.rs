//! Wyoming protocol server, so Home Assistant Assist can use memo for STT and TTS.

mod handler;
mod info;
mod protocol;

use std::future::Future;
use std::sync::Arc;

use memo_core::Engines;
use tokio::net::TcpListener;

pub use protocol::{Event, read_event, write_event};

/// Accept Wyoming connections until `shutdown` resolves.
pub async fn serve(
    listener: TcpListener,
    engines: Arc<Engines>,
    shutdown: impl Future<Output = ()>,
) {
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            () = &mut shutdown => return,
            accepted = listener.accept() => match accepted {
                Ok((stream, peer)) => {
                    let engines = engines.clone();
                    tokio::spawn(async move {
                        if let Err(e) = handler::run(stream, engines).await {
                            tracing::warn!("wyoming connection from {peer} failed: {e:#}");
                        }
                    });
                }
                Err(e) => tracing::warn!("wyoming accept failed: {e}"),
            },
        }
    }
}
