//! Qwen4 building blocks under qualification.
//!
//! Exact integer PLE n-gram indexing and bounded reads from BF16 and packed tables.

pub mod attention;
mod bf16_projection;
pub mod config;
pub mod gdn;
pub mod gguf_gdn;
mod gguf_gsq_rco;
#[cfg(feature = "cuda")]
mod gguf_hybrid;
pub mod gguf_mixed;
mod gguf_moe;
pub mod gguf_ple_rows;
pub mod gguf_ple_weights;
pub mod gguf_prefix;
mod gguf_qsa;
mod gguf_router;
mod gguf_split;
mod gguf_ternary;
pub mod gguf_text;
mod gguf_weight;
pub mod json_object;
pub mod layer_math;
pub mod model;
pub mod moe;
pub mod ngram;
pub mod ple;
pub mod ple_rows;
pub mod q8;
pub mod qsa;
pub mod tokenizer;
