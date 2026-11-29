//! Qwen3.5 GGUF text model support.

pub mod admission;
pub mod cpu;
mod hadamard;
pub mod vision;
#[cfg(target_arch = "x86_64")]
pub(crate) mod vision_math;

#[cfg(test)]
mod qwen38_parity;

#[cfg(test)]
mod qwen38_vision_parity;
