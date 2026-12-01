//! A bias-free projection that can additionally hold 8-bit (Q8_0) weights.
//!
//! Candle's quantized matmul is fast for one token at a time but handles many
//! tokens row by row, so the f32 weights are kept for multi-token inputs (the
//! text prompt) and the 8-bit ones serve frame-by-frame generation.

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Module, Result, Tensor};
use candle_nn::Linear;

#[derive(Clone, Debug)]
pub struct Proj {
    float: Linear,
    quantized: Option<QMatMul>,
}

impl Proj {
    pub fn quantize(&mut self) -> Result<()> {
        if self.quantized.is_none() {
            let weights = QTensor::quantize(self.float.weight(), GgmlDType::Q8_0)?;
            self.quantized = Some(QMatMul::from_qtensor(weights)?);
        }
        Ok(())
    }
}

impl From<Linear> for Proj {
    fn from(float: Linear) -> Self {
        Self {
            float,
            quantized: None,
        }
    }
}

impl Module for Proj {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let single_token = xs.rank() >= 2 && xs.dims()[xs.rank() - 2] == 1;
        match &self.quantized {
            Some(quantized) if single_token => quantized.forward(xs),
            _ => self.float.forward(xs),
        }
    }
}
