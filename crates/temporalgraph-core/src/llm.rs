use async_trait::async_trait;
use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::CoreError;
use crate::types::{EntityEdge, EntityNode, EpisodicNode};

fn default_json_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

/// Entity candidate extracted from an episode by an [`LlmClient`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractedEntity {
    /// Canonical entity name.
    pub name: String,
    /// Semantic labels / types.
    #[serde(default)]
    pub labels: Vec<String>,
    /// Concise summary of the entity.
    #[serde(default)]
    pub summary: String,
    /// Optional structured attributes.
    #[serde(default = "default_json_object")]
    pub attributes: serde_json::Value,
}

/// Fact edge candidate extracted from an episode by an [`LlmClient`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractedEdge {
    /// Name of the source entity (must match an extracted or existing entity).
    pub source_name: String,
    /// Name of the target entity (must match an extracted or existing entity).
    pub target_name: String,
    /// Relation name (e.g., `"WORKS_AT"`).
    pub relation_name: String,
    /// Natural-language statement of the fact.
    pub fact: String,
    /// Optional explicit domain validity start time; defaults to the episode's `valid_at`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_at: Option<DateTime<Utc>>,
    /// Optional explicit domain validity end time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<DateTime<Utc>>,
    /// Optional structured attributes.
    #[serde(default = "default_json_object")]
    pub attributes: serde_json::Value,
}

/// Structured output from episode entity & fact extraction.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractionResult {
    /// Entities mentioned or introduced in the episode.
    #[serde(default)]
    pub entities: Vec<ExtractedEntity>,
    /// Fact edges asserted in the episode.
    #[serde(default)]
    pub edges: Vec<ExtractedEdge>,
}

/// Output of contradiction detection between a newly asserted fact and existing edges.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ContradictionDecision {
    /// UUIDs of existing [`EntityEdge`]s that are contradicted by the new fact.
    #[serde(default)]
    pub contradicted_edge_uuids: Vec<Uuid>,
    /// Optional human-readable explanation of the contradiction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Abstraction over LLM extraction, contradiction detection, and text embedding.
#[async_trait]
pub trait LlmClient: Send + Sync {
    /// Extracts entities and fact edges from an [`EpisodicNode`], given known entities in the group.
    async fn extract_episode(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError>;

    /// Determines which `existing_edges` are contradicted by `new_edge` becoming valid at `new_valid_at`.
    async fn detect_contradictions(
        &self,
        new_edge: &ExtractedEdge,
        new_valid_at: DateTime<Utc>,
        existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError>;

    /// Computes an embedding vector for `text`, or `Ok(None)` if embeddings are disabled.
    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, CoreError>;
}
