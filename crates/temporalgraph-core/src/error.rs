use thiserror::Error;
use uuid::Uuid;

/// Errors returned by `temporalgraph-core` operations.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Invalid input or query parameter.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Requested entity, episode, or edge was not found.
    #[error("{kind} not found in group '{group_id}': {uuid}")]
    NotFound {
        kind: &'static str,
        group_id: String,
        uuid: Uuid,
    },

    /// Error from the underlying graph storage driver.
    #[error("driver error: {0}")]
    Driver(String),

    /// Error from the LLM / embedding client.
    #[error("llm error: {0}")]
    Llm(String),

    /// Serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
