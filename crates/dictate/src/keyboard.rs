//! Key events straight from the kernel's input devices (needs the `input` group),
//! so hold-to-talk works on any compositor.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tokio::sync::mpsc::UnboundedSender;

const EV_KEY: u16 = 1;
const EV_REP_BIT: u64 = 1 << 20;
const EVENT_SIZE: usize = 24;
const RESCAN: Duration = Duration::from_secs(5);

pub const KEY_UP: i32 = 0;
pub const KEY_DOWN: i32 = 1;

#[derive(Debug, Clone, Copy)]
pub struct Key {
    pub code: u16,
    pub value: i32,
}

/// Forward key events from every keyboard, picking up new ones as they appear.
pub fn watch(events: UnboundedSender<Key>) {
    let watched = Arc::new(Mutex::new(HashSet::new()));
    thread::spawn(move || {
        loop {
            for (path, name) in keyboards() {
                if watched.lock().unwrap().insert(path.clone()) {
                    tracing::info!("listening on {name} ({})", path.display());
                    let (events, watched) = (events.clone(), watched.clone());
                    thread::spawn(move || {
                        if let Err(e) = read(&path, &events) {
                            tracing::warn!("{name} ({}): {e}", path.display());
                        }
                        watched.lock().unwrap().remove(&path);
                    });
                }
            }
            thread::sleep(RESCAN);
        }
    });
}

/// Keyboards with key repeat. Our own typing (dotool's virtual keyboard) is
/// skipped so it can never trigger dictation.
fn keyboards() -> Vec<(PathBuf, String)> {
    let devices = fs::read_to_string("/proc/bus/input/devices").unwrap_or_default();
    devices
        .split("\n\n")
        .filter_map(|block| {
            let field = |prefix: &str| {
                block
                    .lines()
                    .find_map(|l| l.strip_prefix(prefix))
                    .unwrap_or_default()
            };
            let name = field("N: Name=").trim_matches('"').to_owned();
            let handlers = field("H: Handlers=");
            let ev = u64::from_str_radix(field("B: EV="), 16).unwrap_or(0);
            let event = handlers
                .split_whitespace()
                .find(|h| h.starts_with("event"))?;
            let keyboard = handlers.split_whitespace().any(|h| h == "kbd") && ev & EV_REP_BIT != 0;
            (keyboard && !name.to_lowercase().contains("dotool"))
                .then(|| (PathBuf::from("/dev/input").join(event), name))
        })
        .collect()
}

fn read(path: &PathBuf, events: &UnboundedSender<Key>) -> std::io::Result<()> {
    let mut device = File::open(path)?;
    let mut buf = [0u8; EVENT_SIZE];
    loop {
        device.read_exact(&mut buf)?;
        let kind = u16::from_le_bytes([buf[16], buf[17]]);
        if kind == EV_KEY {
            let code = u16::from_le_bytes([buf[18], buf[19]]);
            let value = i32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
            if events.send(Key { code, value }).is_err() {
                return Ok(());
            }
        }
    }
}
