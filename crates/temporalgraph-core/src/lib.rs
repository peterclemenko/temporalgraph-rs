//! Transport-free, embeddable bi-temporal knowledge graph engine.
//!
//! `temporalgraph-core` provides:
//! - Bi-temporal graph node and edge types (`EpisodicNode`, `EntityNode`, `EpisodicEdge`, `EntityEdge`)
//!   with explicit `group_id` scoping and `serde` + `schemars` support.
//! - Query and result types (`SearchQuery`, `ScoredFact`, `Subgraph`).
//! - Storage-agnostic `GraphDriver` and `DriverCapabilities` traits without Cypher assumptions.
//! - `TemporalEngine` with per-`(tenant_id, group_id)` write serialization, episode-UUID
//!   idempotency, contradiction-driven edge invalidation, and RRF + `as_of` point-in-time search.
//! - `InMemoryGraphDriver` for deterministic testing and embedded usage.

pub mod driver;
pub mod engine;
pub mod error;
pub mod llm;
pub mod mock;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod types;

pub use driver::{DriverCapabilities, GraphDriver};
pub use engine::TemporalEngine;
pub use error::CoreError;
pub use llm::{ContradictionDecision, ExtractedEdge, ExtractedEntity, ExtractionResult, LlmClient};
pub use mock::InMemoryGraphDriver;
pub use types::{
    EntityEdge, EntityNode, EpisodeInput, EpisodeSource, EpisodicEdge, EpisodicNode, IngestResult,
    ScopeKey, ScoredFact, SearchQuery, Subgraph,
};
