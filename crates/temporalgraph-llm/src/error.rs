use temporalgraph_core::CoreError;
use thiserror::Error;

/// Errors returned by `temporalgraph-llm` operations.
#[derive(Debug, Error)]
pub enum LlmError {
    /// Invalid or missing LLM endpoint configuration.
    #[error("invalid llm configuration: {0}")]
    Config(String),

    /// HTTP transport failure.
    #[error("http request failed: {0}")]
    Http(#[from] reqwest::Error),

    /// Non-success HTTP status returned by the OpenAI-compatible endpoint.
    #[error("llm api returned status {status}: {body}")]
    ApiStatus { status: u16, body: String },

    /// Model output failed JSON or schema validation against the expected `schemars` type.
    #[error("schema validation failed: {0}")]
    SchemaValidation(String),

    /// JSON serialization or deserialization failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// RON configuration parsing failure.
    #[error("ron config parse error: {0}")]
    Ron(#[from] ron::error::SpannedError),

    /// Filesystem I/O failure when loading configuration.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// All bounded retry attempts were exhausted.
    #[error("retries exhausted after {attempts} attempts: {last_error}")]
    RetriesExhausted { attempts: u32, last_error: String },
}

impl From<LlmError> for CoreError {
    fn from(err: LlmError) -> Self {
        CoreError::Llm(err.to_string())
    }
}
