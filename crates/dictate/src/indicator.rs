//! Tray icon (StatusNotifierItem): hidden while idle, shown while the mic is on.

use ksni::{MenuItem, Status, ToolTip, TrayMethods, menu::StandardItem};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Idle,
    /// Push-to-talk: recording while the hotkey is held.
    Listening,
    /// Toggle mode: typing as you speak until the next tap.
    Live,
}

pub struct Indicator {
    state: State,
}

impl ksni::Tray for Indicator {
    fn id(&self) -> String {
        "memo-dictate".into()
    }

    fn title(&self) -> String {
        "memo dictation".into()
    }

    fn icon_name(&self) -> String {
        match self.state {
            State::Live => "media-record",
            State::Idle | State::Listening => "audio-input-microphone",
        }
        .into()
    }

    fn status(&self) -> Status {
        match self.state {
            State::Idle => Status::Passive,
            State::Listening | State::Live => Status::Active,
        }
    }

    fn tool_tip(&self) -> ToolTip {
        let (title, description) = match self.state {
            State::Idle => (
                "memo dictation",
                "Hold Right Ctrl to talk, or tap it to dictate live",
            ),
            State::Listening => ("Listening…", "Release Right Ctrl to type what you said"),
            State::Live => ("Live dictation", "Tap Right Ctrl to stop"),
        };
        ToolTip {
            title: title.into(),
            description: description.into(),
            ..Default::default()
        }
    }

    fn menu(&self) -> Vec<MenuItem<Self>> {
        vec![
            StandardItem {
                label: "Quit".into(),
                icon_name: "application-exit".into(),
                activate: Box::new(|_| std::process::exit(0)),
                ..Default::default()
            }
            .into(),
        ]
    }
}

/// A handle to the tray icon, or a no-op if there's no tray to show it in.
#[derive(Clone)]
pub struct Tray(Option<ksni::Handle<Indicator>>);

impl Tray {
    pub async fn spawn() -> Self {
        match (Indicator { state: State::Idle }).spawn().await {
            Ok(handle) => Self(Some(handle)),
            Err(e) => {
                tracing::warn!("no tray icon: {e}");
                Self(None)
            }
        }
    }

    pub async fn set(&self, state: State) {
        if let Some(handle) = &self.0 {
            handle.update(|tray| tray.state = state).await;
        }
    }
}
