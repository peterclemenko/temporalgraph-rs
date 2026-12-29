use async_trait::async_trait;
use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    ContradictionDecision, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge, ExtractionResult,
    OntologySchema,
};

use crate::error::LlmError;

/// Token accounting metadata returned by an LLM or embedding request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TokenUsage {
    /// Input / prompt tokens consumed.
    pub prompt_tokens: u64,
    /// Output / completion tokens generated.
    pub completion_tokens: u64,
    /// Total tokens consumed.
    pub total_tokens: u64,
    /// Model identifier reported by the backend, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// Structured response pairing a parsed payload with optional [`TokenUsage`] metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse<T> {
    /// Deserialized response payload.
    pub data: T,
    /// Token usage reported by the provider, if available.
    pub usage: Option<TokenUsage>,
}

/// Trait for structured JSON-schema-guided extraction using `schemars` + `serde`.
#[async_trait]
pub trait LlmExtractor: Send + Sync {
    /// Executes a structured completion whose output must conform to `T`'s `JsonSchema`.
    async fn extract_structured<T>(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        schema_name: &str,
    ) -> Result<LlmResponse<T>, LlmError>
    where
        T: DeserializeOwned + JsonSchema + Send;

    /// Extracts entities and fact edges from an [`EpisodicNode`], anchoring relative
    /// temporal expressions (e.g., `"next week"`, `"last quarter"`) to `episode.valid_at`.
    async fn extract_episode(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
    ) -> Result<LlmResponse<ExtractionResult>, LlmError> {
        self.extract_episode_with_ontology(episode, existing_entities, None)
            .await
    }

    /// Extracts entities and fact edges from an [`EpisodicNode`] using an optional
    /// [`OntologySchema`] and deterministic relative temporal resolution anchored to
    /// `episode.valid_at`.
    async fn extract_episode_with_ontology(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
        ontology: Option<&OntologySchema>,
    ) -> Result<LlmResponse<ExtractionResult>, LlmError> {
        let known_names: Vec<&str> = existing_entities.iter().map(|e| e.name.as_str()).collect();
        let ontology_hint = ontology
            .map(OntologySchema::to_prompt_instructions)
            .filter(|s| !s.is_empty())
            .map(|s| format!("\n\n{s}"))
            .unwrap_or_default();
        let system_prompt = format!(
            "You are a bi-temporal knowledge graph extraction engine. \
             Extract canonical entities and factual edges from the episode. \
             Resolve all relative temporal expressions (such as 'yesterday', 'next week', \
             'last quarter', 'in two days') deterministically to ISO-8601 RFC 3339 timestamps \
             anchored to reference_time ({}). \
             Respond strictly with JSON matching the provided schema.{ontology_hint}",
            episode.valid_at.to_rfc3339()
        );
        let user_prompt = serde_json::json!({
            "episode_name": episode.name,
            "source": episode.source,
            "source_description": episode.source_description,
            "reference_time": episode.valid_at,
            "known_entities": known_names,
            "content": episode.content,
        })
        .to_string();

        self.extract_structured(&system_prompt, &user_prompt, "extraction_result")
            .await
    }

    /// Detects which `existing_edges` are contradicted by `new_edge` becoming valid at `new_valid_at`.
    async fn detect_contradictions(
        &self,
        new_edge: &ExtractedEdge,
        new_valid_at: DateTime<Utc>,
        existing_edges: &[EntityEdge],
    ) -> Result<LlmResponse<ContradictionDecision>, LlmError> {
        if existing_edges.is_empty() {
            return Ok(LlmResponse {
                data: ContradictionDecision::default(),
                usage: None,
            });
        }

        let system_prompt = "You are a temporal contradiction detector. \
            Given a newly asserted fact and existing facts, return the UUIDs of existing facts \
            that are superseded or contradicted by the new fact. \
            Respond strictly with JSON matching the provided schema.";
        let candidates: Vec<serde_json::Value> = existing_edges
            .iter()
            .map(|e| {
                serde_json::json!({
                    "uuid": e.uuid,
                    "relation": e.name,
                    "fact": e.fact,
                    "valid_at": e.valid_at,
                    "invalid_at": e.invalid_at,
                })
            })
            .collect();
        let user_prompt = serde_json::json!({
            "new_fact": {
                "source": new_edge.source_name,
                "target": new_edge.target_name,
                "relation": new_edge.relation_name,
                "fact": new_edge.fact,
                "valid_at": new_valid_at,
            },
            "existing_facts": candidates,
        })
        .to_string();

        self.extract_structured(system_prompt, &user_prompt, "contradiction_decision")
            .await
    }
}

/// Trait for generating dense vector embeddings.
#[async_trait]
pub trait Embedder: Send + Sync {
    /// Generates an embedding vector for a single text string.
    async fn embed_one(&self, text: &str) -> Result<LlmResponse<Vec<f32>>, LlmError>;

    /// Generates embedding vectors for a batch of text strings.
    async fn embed_batch(&self, texts: &[String]) -> Result<LlmResponse<Vec<Vec<f32>>>, LlmError>;
}
