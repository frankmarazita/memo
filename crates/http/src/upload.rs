use axum::extract::Multipart;
use memo_core::tasks::blocking;

use crate::AppState;

/// The fields of a multipart transcription upload.
#[derive(Default)]
pub struct Upload {
    pub file: Option<(Vec<u8>, Option<String>)>,
    pub fields: Vec<(String, String)>,
}

impl Upload {
    pub async fn read(mut multipart: Multipart) -> Result<Self, String> {
        let mut upload = Self::default();
        while let Some(field) = multipart.next_field().await.map_err(|e| e.to_string())? {
            let name = field.name().unwrap_or_default().to_owned();
            if name == "file" {
                let extension = field
                    .file_name()
                    .and_then(|n| n.rsplit_once('.'))
                    .map(|(_, ext)| ext.to_ascii_lowercase());
                let bytes = field.bytes().await.map_err(|e| e.to_string())?;
                upload.file = Some((bytes.to_vec(), extension));
            } else {
                upload
                    .fields
                    .push((name, field.text().await.map_err(|e| e.to_string())?));
            }
        }
        Ok(upload)
    }

    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

pub enum TranscribeError {
    Undecodable,
    Engine(anyhow::Error),
}

/// Decode and transcribe uploaded audio: (text, duration in seconds).
pub async fn transcribe(
    state: &AppState,
    bytes: Vec<u8>,
    extension: Option<String>,
) -> Result<(String, f32), TranscribeError> {
    let engines = state.engines.clone();
    let decoded = blocking(move || Ok(memo_audio::decode(&bytes, extension.as_deref())))
        .await
        .map_err(TranscribeError::Engine)?;
    let (pcm, rate) = decoded.map_err(|_| TranscribeError::Undecodable)?;
    if pcm.is_empty() {
        return Ok((String::new(), 0.0));
    }
    let seconds = pcm.len() as f32 / rate as f32;
    let text = blocking(move || engines.stt.get()?.transcribe(&pcm, rate))
        .await
        .map_err(TranscribeError::Engine)?;
    Ok((text, seconds))
}
