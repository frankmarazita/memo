//! One dictation: record the mic, stream it to memo's /stt/live, type the text.

use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, mpsc, watch};
use tokio::time::{Instant, sleep, timeout};
use tokio_tungstenite::tungstenite::Message;

use crate::indicator::{State, Tray};
use crate::output::{Typer, notify};

pub const TAP: Duration = Duration::from_millis(300);
const MAX_SESSION: Duration = Duration::from_secs(5 * 60);
const FINAL_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Hotkey is down; not yet known whether it's a tap or a hold.
    Pending,
    /// Push-to-talk: type everything once the hotkey is released.
    Hold,
    /// Toggled on by a tap: type as you speak until the next tap.
    Live,
}

pub enum Control {
    Finish,
    Abort,
}

pub struct Session {
    pub mode: watch::Sender<Mode>,
    pub commands: mpsc::UnboundedSender<Control>,
    pub started: Instant,
    pub stop_on_release: bool,
}

pub struct Shared {
    pub url: String,
    pub typer: Arc<Mutex<Typer>>,
    pub tray: Tray,
}

impl Session {
    pub fn start(ctx: Arc<Shared>) -> Self {
        let (mode, mode_rx) = watch::channel(Mode::Pending);
        let (commands, commands_rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let tray = ctx.tray.clone();
            if let Err(e) = run(&ctx, mode_rx, commands_rx).await {
                tracing::error!("dictation failed: {e:#}");
                notify(&format!("Failed: {e}"), 5000);
            }
            tray.set(State::Idle).await;
        });
        Self {
            mode,
            commands,
            started: Instant::now(),
            stop_on_release: false,
        }
    }

    pub fn mode(&self) -> Mode {
        *self.mode.borrow()
    }
}

/// Typed text so far, and the server's (append-only) transcript.
#[derive(Default)]
struct Transcript {
    typed: String,
    latest: String,
}

impl Transcript {
    async fn type_new(&mut self, typer: &Mutex<Typer>, text: &str) -> Result<()> {
        let text = text.trim_start();
        if text.len() > self.typed.len() && text.starts_with(&self.typed) {
            typer
                .lock()
                .await
                .type_text(&text[self.typed.len()..])
                .await?;
            self.typed = text.to_owned();
        }
        Ok(())
    }
}

async fn run(
    ctx: &Shared,
    mut mode: watch::Receiver<Mode>,
    mut commands: mpsc::UnboundedReceiver<Control>,
) -> Result<()> {
    // Start recording right away so the first word isn't lost while connecting.
    let mut recorder = Command::new("pw-record")
        .args([
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
            "--raw",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .context("starting pw-record")?;
    let mut audio = recorder.stdout.take().context("pw-record stdout")?;
    let connecting = tokio_tungstenite::connect_async(&ctx.url);
    tokio::pin!(connecting);

    let mut ws = None;
    let mut queued: Vec<Vec<u8>> = Vec::new();
    let mut carry: Option<u8> = None;
    let mut buf = vec![0u8; 8192];
    let mut transcript = Transcript::default();
    let mut recording = true;
    let announce = sleep(TAP);
    let deadline = sleep(MAX_SESSION);
    tokio::pin!(announce, deadline);

    while recording {
        tokio::select! {
            connected = &mut connecting, if ws.is_none() => {
                let (mut socket, _) = connected.with_context(|| format!("can't reach {}", ctx.url))?;
                for frame in queued.drain(..) {
                    socket.send(Message::binary(frame)).await?;
                }
                ws = Some(socket);
            }
            read = audio.read(&mut buf) => match read? {
                0 => recording = false,
                n => {
                    if let Some(frame) = pcm_frame(&mut carry, &buf[..n]) {
                        match ws.as_mut() {
                            Some(socket) => socket.send(Message::binary(frame)).await?,
                            None => queued.push(frame),
                        }
                    }
                }
            },
            message = next_message(&mut ws) => match server_event(message?)? {
                Event::Partial(text) => {
                    transcript.latest = text;
                    if *mode.borrow() == Mode::Live {
                        transcript.type_new(&ctx.typer, &transcript.latest.clone()).await?;
                    }
                }
                Event::Final(_) | Event::Other => {}
            },
            command = commands.recv() => match command {
                Some(Control::Finish) => stop(&mut recorder),
                Some(Control::Abort) | None => return Ok(()),
            },
            Ok(()) = mode.changed() => {
                if *mode.borrow() == Mode::Live {
                    ctx.tray.set(State::Live).await;
                    transcript.type_new(&ctx.typer, &transcript.latest.clone()).await?;
                }
            }
            () = &mut announce => {
                if *mode.borrow() == Mode::Pending {
                    ctx.tray.set(State::Listening).await;
                }
            }
            () = &mut deadline => stop(&mut recorder),
        }
    }

    // The recorder has exited and all its audio is sent (or queued).
    let mut socket = match ws {
        Some(socket) => socket,
        None => {
            connecting
                .await
                .with_context(|| format!("can't reach {}", ctx.url))?
                .0
        }
    };
    for frame in queued.drain(..) {
        socket.send(Message::binary(frame)).await?;
    }
    socket.send(Message::text("done")).await?;
    let started = Instant::now();
    let final_text = timeout(FINAL_TIMEOUT, async {
        while let Some(message) = socket.next().await {
            if let Event::Final(text) = server_event(message?)? {
                return Ok(text);
            }
        }
        Err(anyhow!("connection closed before the final transcript"))
    })
    .await
    .map_err(|_| anyhow!("timed out waiting for the transcript"))??;
    let final_text = final_text.trim();
    tracing::info!(
        "{} chars, final {}ms after stop",
        final_text.len(),
        started.elapsed().as_millis()
    );

    if final_text.is_empty() {
        notify("Didn't catch anything", 1500);
    } else if final_text.starts_with(&transcript.typed) {
        transcript.type_new(&ctx.typer, final_text).await?;
    } else {
        notify(
            &format!("Transcript changed after typing; final was: {final_text}"),
            5000,
        );
    }
    let _ = socket.close(None).await;
    Ok(())
}

/// Connect, stream half a second of silence and wait for the final transcript.
pub async fn check(url: &str) -> Result<()> {
    let started = Instant::now();
    let (mut socket, _) = tokio_tungstenite::connect_async(url)
        .await
        .with_context(|| format!("can't reach {url}"))?;
    socket.send(Message::binary(vec![0u8; 16_000])).await?;
    socket.send(Message::text("done")).await?;
    while let Some(message) = socket.next().await {
        if let Event::Final(_) = server_event(message?)? {
            println!("ok: {url} answered in {}ms", started.elapsed().as_millis());
            return Ok(());
        }
    }
    bail!("connection closed before the final transcript")
}

/// Stop pw-record with SIGTERM so it flushes; its stdout then reaches EOF.
fn stop(recorder: &mut Child) {
    if let Some(pid) = recorder.id() {
        // SAFETY: plain kill(2) on our own child process.
        unsafe { libc::kill(pid as i32, libc::SIGTERM) };
    }
}

/// PCM16 frames must stay sample-aligned; carry an odd trailing byte over.
fn pcm_frame(carry: &mut Option<u8>, chunk: &[u8]) -> Option<Vec<u8>> {
    let mut bytes: Vec<u8> = carry
        .take()
        .into_iter()
        .chain(chunk.iter().copied())
        .collect();
    if bytes.len() % 2 == 1 {
        *carry = bytes.pop();
    }
    (!bytes.is_empty()).then_some(bytes)
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn next_message(ws: &mut Option<Socket>) -> Result<Message> {
    match ws {
        Some(socket) => socket
            .next()
            .await
            .ok_or_else(|| anyhow!("connection closed"))?
            .map_err(Into::into),
        None => std::future::pending().await,
    }
}

enum Event {
    Partial(String),
    Final(String),
    Other,
}

fn server_event(message: Message) -> Result<Event> {
    let Message::Text(text) = message else {
        return Ok(Event::Other);
    };
    let event: Value = serde_json::from_str(&text)?;
    let field = |name: &str| {
        event
            .get(name)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    Ok(match event.get("type").and_then(Value::as_str) {
        Some("partial") => Event::Partial(field("text")),
        Some("final") => Event::Final(field("text")),
        Some("error") => bail!("memo: {}", field("message")),
        _ => Event::Other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_frames_sample_aligned() {
        let mut carry = None;
        assert_eq!(pcm_frame(&mut carry, &[1, 2, 3]), Some(vec![1, 2]));
        assert_eq!(carry, Some(3));
        assert_eq!(pcm_frame(&mut carry, &[4]), Some(vec![3, 4]));
        assert_eq!(pcm_frame(&mut carry, &[5]), None);
        assert_eq!(pcm_frame(&mut carry, &[6, 7, 8]), Some(vec![5, 6, 7, 8]));
    }
}
