//! NVIDIA NeMo-Speech.cpp: streaming speech-to-text (Nemotron) through its C ABI.

mod asr;
mod ffi;
mod runtime;

pub use asr::NemoStt;
pub use runtime::{ModelFile, Runtime};
