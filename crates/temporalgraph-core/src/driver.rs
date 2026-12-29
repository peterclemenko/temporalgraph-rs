use async_trait::async_trait;
use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::CoreError;
use crate::types::{CommunityNode, EntityEdge, EntityNode, EpisodicEdge, EpisodicNode, Subgraph};

/// Declares the capabilities supported by a [`GraphDriver`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DriverCapabilities {
    /// Human-readable driver identifier (e.g., `"in-memory"`, `"grafeo"`, `"neo4j"`).
    pub driver_name: String,
    /// Whether the driver natively supports vector similarity search on embeddings.
    pub supports_vector_search: bool,
    /// Whether the driver natively supports full-text / lexical search.
    pub supports_fulltext_search: bool,
    /// Whether the driver supports multi-hop graph neighborhood traversal.
    pub supports_graph_traversal: bool,
    /// Whether the driver supports ACID transactions.
    pub supports_transactions: bool,
    /// Whether the driver supports batched write operations.
    pub supports_batch_writes: bool,
    /// Maximum supported embedding vector dimensionality, if constrained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_embedding_dims: Option<usize>,
}

impl DriverCapabilities {
    /// Returns `true` if the driver supports a vector index (`supports_vector_search`).
    pub fn vector_index(&self) -> bool {
        self.supports_vector_search
    }

    /// Returns `true` if the driver supports a full-text index (`supports_fulltext_search`).
    pub fn fulltext_index(&self) -> bool {
        self.supports_fulltext_search
    }

    /// Returns `true` if the driver supports transactional invalidations (`supports_transactions`).
    pub fn transactional_invalidations(&self) -> bool {
        self.supports_transactions
    }
}

/// Transport-free, query-language-agnostic persistence interface for temporal knowledge graphs.
///
/// Implementations must enforce `group_id` isolation on every read and write and must
/// never hard-delete invalidated edges when [`GraphDriver::invalidate_edge`] is called.
#[async_trait]
pub trait GraphDriver: Send + Sync {
    /// Returns the static/runtime capabilities of this driver.
    fn capabilities(&self) -> DriverCapabilities;

    /// Verifies that the underlying storage backend is reachable and healthy.
    async fn health_check(&self) -> Result<(), CoreError>;

    /// Persists an [`EpisodicNode`].
    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError>;

    /// Retrieves an [`EpisodicNode`] by `group_id` and `uuid`.
    async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError>;

    /// Lists up to `limit` [`EpisodicNode`]s in `group_id`, ordered by `valid_at` descending
    /// with deterministic `uuid` ascending tie-breaking.
    async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError>;

    /// Persists or updates an [`EntityNode`].
    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError>;

    /// Retrieves an [`EntityNode`] by `group_id` and `uuid`.
    async fn get_entity(&self, group_id: &str, uuid: Uuid)
    -> Result<Option<EntityNode>, CoreError>;

    /// Finds an [`EntityNode`] in `group_id` by exact/canonical name.
    async fn find_entity_by_name(
        &self,
        group_id: &str,
        name: &str,
    ) -> Result<Option<EntityNode>, CoreError>;

    /// Persists an [`EpisodicEdge`] linking an episode to an entity.
    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError>;

    /// Persists or updates an [`EntityEdge`].
    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError>;

    /// Retrieves a single [`EntityEdge`] by `group_id` and `uuid`.
    async fn get_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityEdge>, CoreError>;

    /// Returns all [`EntityEdge`]s incident to `node_uuid` in `group_id` (including invalidated).
    async fn get_entity_edges(
        &self,
        group_id: &str,
        node_uuid: Uuid,
    ) -> Result<Vec<EntityEdge>, CoreError>;

    /// Finds all [`EntityEdge`]s between `source_uuid` and `target_uuid` in `group_id`.
    /// If `name` is `Some`, filters to edges with that relation name.
    async fn find_edges_between(
        &self,
        group_id: &str,
        source_uuid: Uuid,
        target_uuid: Uuid,
        name: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError>;

    /// Marks an [`EntityEdge`] as invalidated without deleting it from storage.
    async fn invalidate_edge(
        &self,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
    ) -> Result<(), CoreError>;

    /// Performs a lexical/full-text search over [`EntityEdge`] facts in `group_id`.
    async fn search_edges_text(
        &self,
        group_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<EntityEdge>, CoreError>;

    /// Performs a vector similarity search over [`EntityEdge`] fact embeddings in `group_id`.
    /// Returns pairs of `(edge, similarity_score)` ordered by descending similarity.
    async fn search_edges_vector(
        &self,
        group_id: &str,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError>;

    /// Extracts a [`Subgraph`] up to `max_hops` from `center_uuid` in `group_id`,
    /// optionally filtered to facts valid at `as_of`.
    ///
    /// When `max_hops == 0`, returns only `center_uuid` (if present) with no edges.
    /// Values `>= 1` are clamped to `1..=8`.
    async fn get_subgraph(
        &self,
        group_id: &str,
        center_uuid: Uuid,
        max_hops: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError>;

    /// Lists up to `limit` [`EntityNode`]s in `group_id`.
    async fn list_entities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EntityNode>, CoreError>;

    /// Deletes a single [`EpisodicNode`] (and its incident [`EpisodicEdge`]s) by `group_id` and `uuid`.
    /// Returns `true` if an episode was deleted.
    async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError>;

    /// Deletes all [`EntityEdge`]s matching `edge_name` in `group_id`.
    /// Returns the number of deleted edges.
    async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError>;

    /// Purges all nodes, edges, and communities belonging to `group_id`.
    async fn delete_group(&self, group_id: &str) -> Result<(), CoreError>;

    /// Persists or updates a [`CommunityNode`].
    async fn save_community(&self, community: &CommunityNode) -> Result<(), CoreError>;

    /// Persists or updates a batch of [`CommunityNode`]s.
    ///
    /// Drivers with `supports_batch_writes == true` may override this with a single
    /// batched/transactional write; the default implementation falls back to sequential saves.
    async fn save_communities_batch(&self, communities: &[CommunityNode]) -> Result<(), CoreError> {
        for community in communities {
            self.save_community(community).await?;
        }
        Ok(())
    }

    /// Lists up to `limit` [`CommunityNode`]s in `group_id`.
    async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError>;
}
