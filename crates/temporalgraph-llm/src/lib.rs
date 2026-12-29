//! LLM extraction and embedding abstractions for `temporalgraph`.
//!
//! Provides:
//! - [`LlmExtractor`] and [`Embedder`] traits with `schemars`-derived JSON Schema outputs.
//! - [`OpenAiCompatibleClient`] supporting OpenAI, Ollama (`/v1`), and local endpoints with
//!   bounded retry/backoff and token usage capture.
//! - [`LlmEndpointConfig`] and [`TemporalGraphConfig`] loadable from `config/temporalgraph.ron`.

pub mod config;
pub mod error;
pub mod openai;
pub mod traits;

pub use config::{LlmEndpointConfig, PromptOverrides, TemporalGraphConfig};
pub use error::LlmError;
pub use openai::{CumulativeUsage, OpenAiCompatibleClient};
pub use traits::{Embedder, LlmExtractor, LlmResponse, TokenUsage};
