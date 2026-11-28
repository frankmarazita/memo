//! Speech engine adapters behind memo-core's ports.

pub mod nemo;
#[cfg(feature = "pocket")]
pub mod pocket;
