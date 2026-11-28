//! NVIDIA NeMo-Speech.cpp: streaming STT (Nemotron) and MagpieTTS through its C ABI.

mod asr;
mod ffi;
mod magpie;
mod runtime;

pub use asr::NemoStt;
pub use magpie::MagpieTts;
pub use runtime::{ModelFile, Runtime};
