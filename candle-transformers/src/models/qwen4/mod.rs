//! Qwen4 building blocks under qualification.
//!
//! Exact integer PLE n-gram indexing and bounded reads from BF16 and packed tables.

pub mod attention;
mod bf16_projection;
pub mod config;
pub mod gdn;
pub mod gguf_ple_rows;
pub mod layer_math;
pub mod model;
pub mod moe;
pub mod ngram;
pub mod ple;
pub mod ple_rows;
pub mod q8;
pub mod qsa;
pub mod tokenizer;
