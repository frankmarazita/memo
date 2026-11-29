//! Push-to-talk and live dictation for the Linux desktop, backed by memo.
//!
//! Hold the hotkey (default Right Ctrl) to talk and the text is typed when you
//! let go; tap it to dictate live, typing as you speak, and tap again to stop.

#[cfg(target_os = "linux")]
mod indicator;
#[cfg(target_os = "linux")]
mod keyboard;
#[cfg(target_os = "linux")]
mod output;
#[cfg(target_os = "linux")]
mod session;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("memo-dictate only runs on Linux");
}

#[cfg(target_os = "linux")]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    use std::sync::Arc;

    use keyboard::{KEY_DOWN, KEY_UP};
    use session::{Control, Mode, Session, Shared, TAP};
    use tokio::sync::Mutex;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .init();

    // wss:// needs a TLS crypto provider; pick ring explicitly.
    let _ = rustls::crypto::ring::default_provider().install_default();

    let base = std::env::var("MEMO_URL").unwrap_or_else(|_| "http://localhost:8000".into());
    let hotkey: u16 = std::env::var("MEMO_HOTKEY")
        .ok()
        .and_then(|k| k.parse().ok())
        .unwrap_or(97); // KEY_RIGHTCTRL
    let url = format!(
        "{}/stt/live",
        base.trim_end_matches('/').replacen("http", "ws", 1)
    );
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("--check") => return session::check(&url).await,
        Some("-h" | "--help") => {
            println!(
                "memo-dictate {} - push-to-talk and live dictation backed by memo\n\n\
                 Usage: memo-dictate [--check | --help | --version]\n\n\
                 Hold the hotkey to talk (typed on release); tap it to dictate live, tap again to stop.\n\
                 --check  stream a moment of silence to the server and wait for the reply\n\n\
                 Environment: MEMO_URL (http://localhost:8000), MEMO_HOTKEY (evdev code, 97 = Right Ctrl)",
                env!("CARGO_PKG_VERSION")
            );
            return Ok(());
        }
        Some("-V" | "--version") => {
            println!("memo-dictate {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some(other) => anyhow::bail!("unknown argument {other:?}; see memo-dictate --help"),
    }

    let ctx = Arc::new(Shared {
        url: url.clone(),
        typer: Arc::new(Mutex::new(output::Typer::new())),
        tray: indicator::Tray::spawn().await,
    });

    let (keys_tx, mut keys) = tokio::sync::mpsc::unbounded_channel();
    keyboard::watch(keys_tx);
    tracing::info!("ready: hold or tap key {hotkey} -> {url}");

    let mut active: Option<Session> = None;
    while let Some(key) = keys.recv().await {
        if key.code != hotkey {
            // Using the hotkey as a modifier (e.g. Ctrl+C) isn't dictation.
            if key.value == KEY_DOWN && active.as_ref().is_some_and(|s| s.mode() == Mode::Pending) {
                let _ = active.take().map(|s| s.commands.send(Control::Abort));
            }
            continue;
        }
        match key.value {
            KEY_DOWN => match &mut active {
                None => active = Some(Session::start(ctx.clone())),
                Some(session) if session.mode() == Mode::Live => session.stop_on_release = true,
                Some(_) => {}
            },
            KEY_UP => {
                let Some(session) = active.as_mut() else {
                    continue;
                };
                match session.mode() {
                    Mode::Live if session.stop_on_release => {
                        let _ = session.commands.send(Control::Finish);
                        active = None;
                    }
                    Mode::Pending if session.started.elapsed() >= TAP => {
                        let _ = session.mode.send(Mode::Hold);
                        let _ = session.commands.send(Control::Finish);
                        active = None;
                    }
                    Mode::Pending => {
                        let _ = session.mode.send(Mode::Live);
                    }
                    Mode::Live | Mode::Hold => {}
                }
            }
            _ => {}
        }
    }
    Ok(())
}
