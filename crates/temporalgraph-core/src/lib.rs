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
pub mod ontology;
#[cfg(feature = "otel")]
pub mod telemetry;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod types;

pub use driver::{DriverCapabilities, GraphDriver};
pub use engine::{EngineConfig, TemporalEngine};
pub use error::CoreError;
pub use llm::{ContradictionDecision, ExtractedEdge, ExtractedEntity, ExtractionResult, LlmClient};
pub use mock::InMemoryGraphDriver;
pub use ontology::{EdgeTypeSpec, EntityTypeSpec, OntologySchema};
pub use types::{
    BuildCommunitiesResult, CommunityNode, EntityEdge, EntityNode, EpisodeInput,
    EpisodeSearchResult, EpisodeSource, EpisodicEdge, EpisodicNode, IngestResult, NodeSearchResult,
    ScopeKey, ScoredFact, SearchPreset, SearchQuery, Subgraph,
};
