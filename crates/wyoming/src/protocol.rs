//! Wire format: a JSON header line, then `data_length` bytes of JSON data and
//! `payload_length` bytes of payload.

use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Wyoming protocol version memo speaks (matches the Python reference library).
const VERSION: &str = "1.11.0";

#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub kind: String,
    pub data: Map<String, Value>,
    pub payload: Vec<u8>,
}

impl Event {
    pub fn new(kind: &str, data: Value) -> Self {
        let data = match data {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        Self {
            kind: kind.to_owned(),
            data,
            payload: Vec::new(),
        }
    }

    pub fn with_payload(mut self, payload: Vec<u8>) -> Self {
        self.payload = payload;
        self
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(Value::as_str)
    }

    pub fn int(&self, key: &str) -> Option<u64> {
        self.data.get(key).and_then(Value::as_u64)
    }
}

pub async fn read_event(reader: &mut (impl AsyncBufRead + Unpin)) -> Result<Option<Event>> {
    let mut line = String::new();
    if reader.read_line(&mut line).await? == 0 {
        return Ok(None);
    }
    let header: Map<String, Value> = serde_json::from_str(&line).context("invalid event header")?;
    let kind = header
        .get("type")
        .and_then(Value::as_str)
        .context("event without type")?
        .to_owned();
    let mut data = header
        .get("data")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(len) = header
        .get("data_length")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
    {
        let mut bytes = vec![0; len as usize];
        reader.read_exact(&mut bytes).await?;
        let extra: Map<String, Value> =
            serde_json::from_slice(&bytes).context("invalid event data")?;
        data.extend(extra);
    }
    let mut payload = Vec::new();
    if let Some(len) = header
        .get("payload_length")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
    {
        payload.resize(len as usize, 0);
        reader.read_exact(&mut payload).await?;
    }
    Ok(Some(Event {
        kind,
        data,
        payload,
    }))
}

pub async fn write_event(writer: &mut (impl AsyncWrite + Unpin), event: &Event) -> Result<()> {
    let mut header = json!({"type": event.kind, "version": VERSION});
    let data = if event.data.is_empty() {
        Vec::new()
    } else {
        serde_json::to_vec(&event.data)?
    };
    if !data.is_empty() {
        header["data_length"] = data.len().into();
    }
    if !event.payload.is_empty() {
        header["payload_length"] = event.payload.len().into();
    }
    let mut frame = serde_json::to_vec(&header)?;
    frame.push(b'\n');
    frame.extend_from_slice(&data);
    frame.extend_from_slice(&event.payload);
    writer.write_all(&frame).await?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn round_trips_data_and_payload() {
        let event = Event::new(
            "audio-chunk",
            json!({"rate": 16000, "width": 2, "channels": 1}),
        )
        .with_payload(vec![1, 2, 3]);
        let mut wire = Vec::new();
        write_event(&mut wire, &event).await.unwrap();
        let header_end = wire.iter().position(|&b| b == b'\n').unwrap();
        let header: Value = serde_json::from_slice(&wire[..header_end]).unwrap();
        assert_eq!(header["payload_length"], 3);
        assert!(header.get("data").is_none());
        let parsed = read_event(&mut wire.as_slice()).await.unwrap().unwrap();
        assert_eq!(parsed, event);
    }

    #[tokio::test]
    async fn reads_inline_data_and_eof() {
        let wire = b"{\"type\": \"describe\", \"data\": {\"a\": 1}}\n";
        let event = read_event(&mut wire.as_slice()).await.unwrap().unwrap();
        assert_eq!(event.kind, "describe");
        assert_eq!(event.int("a"), Some(1));
        assert!(read_event(&mut b"".as_slice()).await.unwrap().is_none());
    }
}
