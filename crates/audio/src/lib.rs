//! Audio file decoding (uploads) and encoding (responses).

pub mod decode;
pub mod encode;

pub use decode::{DecodeError, decode};
pub use encode::{Format, encode};
