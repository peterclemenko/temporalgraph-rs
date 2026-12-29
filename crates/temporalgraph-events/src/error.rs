use temporalgraph_core::CoreError;
use thiserror::Error;

/// Errors returned by `temporalgraph-events` consumers, publishers, and bridges.
#[derive(Debug, Error)]
pub enum EventError {
    /// Malformed inbound payload or missing routing metadata (`group_id`, etc.).
    #[error("invalid event message: {0}")]
    InvalidMessage(String),

    /// Underlying `temporalgraph-core` engine error.
    #[error("engine error: {0}")]
    Engine(#[from] CoreError),

    /// Broker connection or transport error (eligible for reconnect).
    #[error("broker connection error: {0}")]
    Connection(String),

    /// Broker publish or acknowledgement error.
    #[error("broker operation failed: {0}")]
    Broker(String),

    /// JSON serialization/deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}
