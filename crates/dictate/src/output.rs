//! Typing text into the focused window, and desktop notifications.

use std::process::Stdio;

use anyhow::{Context, Result};
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};

/// One long-lived dotool process, so its virtual keyboard is registered once
/// and the first characters of each dictation aren't lost.
pub struct Typer {
    dotool: Option<(Child, ChildStdin)>,
}

impl Typer {
    pub fn new() -> Self {
        let dotool = Command::new("dotool")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .ok()
            .and_then(|mut child| {
                let stdin = child.stdin.take()?;
                Some((child, stdin))
            });
        if dotool.is_none() {
            tracing::warn!("dotool not found; transcripts go to the clipboard instead");
        }
        Self { dotool }
    }

    pub async fn type_text(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match &mut self.dotool {
            Some((_, stdin)) => {
                stdin
                    .write_all(format!("type {}\n", text.replace('\n', " ")).as_bytes())
                    .await?;
                stdin.flush().await?;
            }
            None => {
                let mut child = Command::new("wl-copy")
                    .arg(text)
                    .spawn()
                    .context("wl-copy")?;
                child.wait().await?;
                notify(&format!("Copied to clipboard: {text}"), 4000);
            }
        }
        Ok(())
    }
}

pub fn notify(body: &str, timeout_ms: u32) {
    let spawned = Command::new("notify-send")
        .args([
            "-a",
            "memo",
            "-t",
            &timeout_ms.to_string(),
            "Dictation",
            body,
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if let Err(e) = spawned {
        tracing::warn!("notify-send: {e}");
    }
}
