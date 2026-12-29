use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

fn default_tenant_id() -> String {
    "default".to_string()
}

fn default_search_limit() -> usize {
    10
}

fn default_json_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

/// Logical isolation key combining tenant and graph group identifiers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct ScopeKey {
    /// Tenant identifier (defaults to `"default"`).
    #[serde(default = "default_tenant_id")]
    pub tenant_id: String,
    /// Graph namespace / group identifier.
    pub group_id: String,
}

impl ScopeKey {
    /// Creates a new `ScopeKey`.
    pub fn new(tenant_id: impl Into<String>, group_id: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            group_id: group_id.into(),
        }
    }

    /// Creates a `ScopeKey` using the `"default"` tenant.
    pub fn for_group(group_id: impl Into<String>) -> Self {
        Self::new(default_tenant_id(), group_id)
    }
}

/// Source modality of an ingested episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeSource {
    /// Unstructured plain text or document excerpt.
    Text,
    /// Conversational message turn.
    Message,
    /// Structured JSON payload.
    Json,
}

/// Input payload for ingesting a new episode into [`crate::TemporalEngine`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EpisodeInput {
    /// Optional caller-supplied episode UUID for idempotency.
    /// If omitted, a random v4 UUID is generated.
    #[serde(default)]
    pub uuid: Option<Uuid>,
    /// Tenant identifier (defaults to `"default"` when `None`).
    #[serde(default)]
    pub tenant_id: Option<String>,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Human-readable episode name.
    pub name: String,
    /// Source modality.
    pub source: EpisodeSource,
    /// Free-form description of the source (e.g., `"slack:#eng"`).
    #[serde(default)]
    pub source_description: String,
    /// Raw episode content.
    pub content: String,
    /// Reference timestamp in world/domain time (`valid_at`).
    pub reference_time: DateTime<Utc>,
}

/// An episode node recording a raw observation or event in time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EpisodicNode {
    /// Unique identifier for this episode.
    pub uuid: Uuid,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Human-readable episode name.
    pub name: String,
    /// Source modality.
    pub source: EpisodeSource,
    /// Free-form description of the source.
    #[serde(default)]
    pub source_description: String,
    /// Raw episode content.
    pub content: String,
    /// Time at which the episode occurred in the domain.
    pub valid_at: DateTime<Utc>,
    /// Time at which the episode was invalidated in the domain, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<DateTime<Utc>>,
    /// Transaction time when this record was created.
    pub created_at: DateTime<Utc>,
    /// Transaction time when this record was expired/superseded, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expired_at: Option<DateTime<Utc>>,
    /// UUIDs of entity edges derived from this episode.
    #[serde(default)]
    pub entity_edges: Vec<Uuid>,
}

/// A canonical entity node in the temporal knowledge graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EntityNode {
    /// Unique identifier for this entity.
    pub uuid: Uuid,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Canonical entity name.
    pub name: String,
    /// Semantic labels / types (e.g., `["Person"]`, `["Organization"]`).
    #[serde(default)]
    pub labels: Vec<String>,
    /// Concise summary of the entity.
    #[serde(default)]
    pub summary: String,
    /// Arbitrary structured attributes.
    #[serde(default = "default_json_object")]
    pub attributes: serde_json::Value,
    /// Optional embedding vector for the entity name/summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name_embedding: Option<Vec<f32>>,
    /// Time at which the entity became valid in the domain.
    pub valid_at: DateTime<Utc>,
    /// Time at which the entity became invalid in the domain, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<DateTime<Utc>>,
    /// Transaction time when this record was created.
    pub created_at: DateTime<Utc>,
    /// Transaction time when this record was expired/superseded, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expired_at: Option<DateTime<Utc>>,
}

/// Provenance edge linking an [`EpisodicNode`] to an [`EntityNode`] mentioned in it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EpisodicEdge {
    /// Unique identifier for this edge.
    pub uuid: Uuid,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Source [`EpisodicNode`] UUID.
    pub source_node_uuid: Uuid,
    /// Target [`EntityNode`] UUID.
    pub target_node_uuid: Uuid,
    /// Time at which the mention became valid in the domain.
    pub valid_at: DateTime<Utc>,
    /// Time at which the mention became invalid in the domain, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<DateTime<Utc>>,
    /// Transaction time when this record was created.
    pub created_at: DateTime<Utc>,
    /// Transaction time when this record was expired/superseded, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expired_at: Option<DateTime<Utc>>,
}

/// A bi-temporal fact edge connecting two [`EntityNode`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EntityEdge {
    /// Unique identifier for this fact edge.
    pub uuid: Uuid,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Source [`EntityNode`] UUID.
    pub source_node_uuid: Uuid,
    /// Target [`EntityNode`] UUID.
    pub target_node_uuid: Uuid,
    /// Relation name (e.g., `"WORKS_AT"`, `"LIVES_IN"`).
    pub name: String,
    /// Natural-language statement of the fact.
    pub fact: String,
    /// Optional embedding vector for `fact`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fact_embedding: Option<Vec<f32>>,
    /// Provenance episode UUIDs that support this fact.
    #[serde(default)]
    pub episodes: Vec<Uuid>,
    /// Arbitrary structured attributes.
    #[serde(default = "default_json_object")]
    pub attributes: serde_json::Value,
    /// Time at which this fact became valid in the domain.
    pub valid_at: DateTime<Utc>,
    /// Time at which this fact ceased to be valid in the domain, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<DateTime<Utc>>,
    /// Transaction time when this record was created.
    pub created_at: DateTime<Utc>,
    /// Transaction time when this record was expired/superseded, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expired_at: Option<DateTime<Utc>>,
}

impl EntityEdge {
    /// Returns `true` if this fact is valid at domain time `t` (`valid_at <= t < invalid_at`).
    pub fn is_valid_at(&self, t: DateTime<Utc>) -> bool {
        self.valid_at <= t && self.invalid_at.is_none_or(|inv| t < inv)
    }

    /// Returns `true` if this record was known at transaction time `tx`
    /// (`created_at <= tx < expired_at`).
    pub fn is_known_at(&self, tx: DateTime<Utc>) -> bool {
        self.created_at <= tx && self.expired_at.is_none_or(|exp| tx < exp)
    }

    /// Evaluates whether this edge matches a query's temporal filters.
    ///
    /// - When `as_of` is `Some(t)`, checks domain validity at `t` (`valid_at <= t < invalid_at`).
    ///   If `tx_as_of` is also `Some(tx)`, checks transaction-time visibility at `tx`.
    /// - When `as_of` is `None` and `include_invalid` is `false`, returns only currently active
    ///   facts (`invalid_at.is_none() && expired_at.is_none()`).
    pub fn matches_temporal(
        &self,
        as_of: Option<DateTime<Utc>>,
        tx_as_of: Option<DateTime<Utc>>,
        include_invalid: bool,
    ) -> bool {
        if let Some(tx) = tx_as_of
            && !self.is_known_at(tx)
        {
            return false;
        }
        match as_of {
            Some(t) => include_invalid || self.is_valid_at(t),
            None => {
                if include_invalid {
                    true
                } else {
                    self.invalid_at.is_none() && self.expired_at.is_none()
                }
            }
        }
    }
}

/// Query parameters for searching facts in [`crate::TemporalEngine`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SearchQuery {
    /// Tenant identifier (defaults to `"default"` when `None`).
    #[serde(default)]
    pub tenant_id: Option<String>,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Natural-language search query.
    pub query: String,
    /// Optional precomputed query embedding vector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_embedding: Option<Vec<f32>>,
    /// Maximum number of facts to return.
    #[serde(default = "default_search_limit")]
    pub limit: usize,
    /// Point-in-time valid-time filter (`valid_at <= as_of < invalid_at`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub as_of: Option<DateTime<Utc>>,
    /// Optional transaction-time filter (`created_at <= tx_as_of < expired_at`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_as_of: Option<DateTime<Utc>>,
    /// Optional center entity UUID to boost/include graph-local facts via traversal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center_node_uuid: Option<Uuid>,
    /// Optional filter restricting results to edges with one of these relation names.
    #[serde(default)]
    pub edge_names: Vec<String>,
    /// Optional entity label filter (expanded via `OntologySchema` when configured).
    #[serde(default)]
    pub entity_labels: Vec<String>,
    /// When `true`, includes invalidated/expired facts.
    #[serde(default)]
    pub include_invalid: bool,
    /// Optional RRF smoothing constant `k` (defaults to `60.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rrf_k: Option<f32>,
}

impl SearchQuery {
    /// Creates a basic `SearchQuery` for a group.
    pub fn new(group_id: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            tenant_id: None,
            group_id: group_id.into(),
            query: query.into(),
            query_embedding: None,
            limit: default_search_limit(),
            as_of: None,
            tx_as_of: None,
            center_node_uuid: None,
            edge_names: Vec::new(),
            entity_labels: Vec::new(),
            include_invalid: false,
            rrf_k: None,
        }
    }
}

/// A search result pairing an [`EntityEdge`] with its RRF score and rank provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScoredFact {
    /// The matched fact edge.
    pub edge: EntityEdge,
    /// Combined Reciprocal Rank Fusion (RRF) score.
    pub score: f32,
    /// Optional hydrated source entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_entity: Option<EntityNode>,
    /// Optional hydrated target entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_entity: Option<EntityNode>,
    /// 1-based rank in the lexical/text retrieval list, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_text: Option<usize>,
    /// 1-based rank in the vector similarity retrieval list, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_vector: Option<usize>,
    /// 1-based rank in the graph traversal retrieval list, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_graph: Option<usize>,
}

/// A localized subgraph extracted around a center entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Subgraph {
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Entity nodes in the subgraph.
    #[serde(default)]
    pub nodes: Vec<EntityNode>,
    /// Entity edges in the subgraph.
    #[serde(default)]
    pub edges: Vec<EntityEdge>,
    /// Episodes referenced by the subgraph's edges.
    #[serde(default)]
    pub episodes: Vec<EpisodicNode>,
}

/// Community node produced by explicit `build_communities` label propagation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CommunityNode {
    /// Unique identifier for this community.
    pub uuid: Uuid,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// Human-readable community name.
    pub name: String,
    /// Collated summary of member entities and facts.
    pub summary: String,
    /// UUIDs of member [`EntityNode`]s.
    #[serde(default)]
    pub member_entity_uuids: Vec<Uuid>,
    /// Timestamp when the community was built.
    pub created_at: DateTime<Utc>,
}

/// Result returned by [`crate::TemporalEngine::build_communities`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BuildCommunitiesResult {
    /// Groups processed.
    pub group_ids: Vec<String>,
    /// Total communities created or updated.
    pub communities_created: usize,
    /// Number of label-propagation sweeps executed.
    pub sweeps: usize,
    /// Whether label propagation converged before hitting the sweep cap.
    pub converged: bool,
}

/// Target preset for unified search queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchPreset {
    /// Search entity fact edges (default).
    Edges,
    /// Search entity nodes.
    Nodes,
    /// Search episodic records.
    Episodes,
}

/// Ranked entity node returned by [`crate::TemporalEngine::search_nodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeSearchResult {
    /// Matched entity node.
    pub entity: EntityNode,
    /// Relevance score.
    pub score: f32,
}

/// Ranked episode returned by [`crate::TemporalEngine::search_episodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EpisodeSearchResult {
    /// Matched episode node.
    pub episode: EpisodicNode,
    /// Relevance score.
    pub score: f32,
}

/// Result of ingesting an episode into [`crate::TemporalEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct IngestResult {
    /// UUID of the episode.
    pub episode_uuid: Uuid,
    /// Explicit graph group / namespace identifier.
    pub group_id: String,
    /// `true` if this episode UUID had already been ingested (idempotent no-op).
    pub deduplicated: bool,
    /// Number of entities created or resolved.
    pub entities_processed: usize,
    /// Number of new entity edges created.
    pub edges_created: usize,
    /// Number of existing entity edges invalidated due to contradictions.
    pub edges_invalidated: usize,
}
