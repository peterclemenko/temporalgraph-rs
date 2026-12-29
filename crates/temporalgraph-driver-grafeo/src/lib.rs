//! Grafeo embedded/client [`GraphDriver`] wrapper behind explicit capability flags.
//!
//! `grafeo-core` (0.6.2) exposes low-level storage primitives (`RowGroupStore`, `ChunkedAdjacency`)
//! rather than a high-level transactional query engine. Unverified upstream `grafeo-core`
//! integration is isolated behind `#[cfg(feature = "experimental-grafeo-core")]` with `TODO`
//! markers, while `GrafeoDriver` delegates to an embedded in-memory store so the workspace
//! remains green and testable.

use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    CommunityNode, CoreError, DriverCapabilities, EntityEdge, EntityNode, EpisodicEdge,
    EpisodicNode, GraphDriver, InMemoryGraphDriver, Subgraph,
};
use uuid::Uuid;

fn default_true() -> bool {
    true
}

/// Configuration for the embedded/client Grafeo driver.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrafeoConfig {
    /// Optional on-disk data directory for persistent Grafeo storage.
    #[serde(default)]
    pub data_dir: Option<PathBuf>,
    /// Open in read-only mode when true.
    #[serde(default)]
    pub read_only: bool,
    /// Advertise vector search capability.
    #[serde(default = "default_true")]
    pub enable_vector_search: bool,
    /// Advertise fulltext search capability.
    #[serde(default = "default_true")]
    pub enable_fulltext_search: bool,
    /// Advertise graph traversal capability.
    #[serde(default = "default_true")]
    pub enable_graph_traversal: bool,
}

impl Default for GrafeoConfig {
    fn default() -> Self {
        Self {
            data_dir: None,
            read_only: false,
            enable_vector_search: true,
            enable_fulltext_search: true,
            enable_graph_traversal: true,
        }
    }
}

/// Grafeo [`GraphDriver`] wrapper with configurable capability reporting.
pub struct GrafeoDriver {
    config: GrafeoConfig,
    backing: InMemoryGraphDriver,
    persist_lock: Mutex<()>,
}

impl GrafeoDriver {
    /// Opens a [`GrafeoDriver`] with `config`.
    ///
    /// When `config.data_dir` is set, loads any existing `snapshot.json` from that directory
    /// and persists subsequent mutations atomically to disk.
    pub fn open(config: GrafeoConfig) -> Result<Self, CoreError> {
        let backing = if let Some(ref dir) = config.data_dir {
            if !config.read_only {
                std::fs::create_dir_all(dir)
                    .map_err(|e| CoreError::Driver(format!("grafeo create data_dir error: {e}")))?;
            }
            let snapshot_path = dir.join("snapshot.json");
            if snapshot_path.exists() {
                let bytes = std::fs::read(&snapshot_path)
                    .map_err(|e| CoreError::Driver(format!("grafeo read snapshot error: {e}")))?;
                InMemoryGraphDriver::from_snapshot_json(&bytes)?
            } else {
                InMemoryGraphDriver::new()
            }
        } else {
            InMemoryGraphDriver::new()
        };

        Ok(Self {
            config,
            backing,
            persist_lock: Mutex::new(()),
        })
    }

    fn persist_if_configured(&self) -> Result<(), CoreError> {
        let Some(ref dir) = self.config.data_dir else {
            return Ok(());
        };
        if self.config.read_only {
            return Ok(());
        }
        let _guard = self
            .persist_lock
            .lock()
            .map_err(|e| CoreError::Driver(format!("grafeo persist lock poisoned: {e}")))?;
        let bytes = self.backing.export_snapshot_json()?;
        let tmp_path = dir.join("snapshot.json.tmp");
        let final_path = dir.join("snapshot.json");
        std::fs::write(&tmp_path, bytes)
            .map_err(|e| CoreError::Driver(format!("grafeo write snapshot error: {e}")))?;
        std::fs::rename(&tmp_path, &final_path)
            .map_err(|e| CoreError::Driver(format!("grafeo rename snapshot error: {e}")))?;
        Ok(())
    }

    /// Returns the driver configuration.
    pub fn config(&self) -> &GrafeoConfig {
        &self.config
    }
}

#[async_trait]
impl GraphDriver for GrafeoDriver {
    fn capabilities(&self) -> DriverCapabilities {
        DriverCapabilities {
            driver_name: "grafeo".to_string(),
            supports_vector_search: self.config.enable_vector_search,
            supports_fulltext_search: self.config.enable_fulltext_search,
            supports_graph_traversal: self.config.enable_graph_traversal,
            supports_transactions: false,
            supports_batch_writes: false,
            max_embedding_dims: None,
        }
    }

    async fn health_check(&self) -> Result<(), CoreError> {
        self.backing.health_check().await
    }

    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing.save_episode(episode).await?;
        self.persist_if_configured()
    }

    async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError> {
        self.backing.get_episode(group_id, uuid).await
    }

    async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError> {
        self.backing.list_episodes(group_id, limit).await
    }

    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing.save_entity(entity).await?;
        self.persist_if_configured()
    }

    async fn get_entity(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityNode>, CoreError> {
        self.backing.get_entity(group_id, uuid).await
    }

    async fn find_entity_by_name(
        &self,
        group_id: &str,
        name: &str,
    ) -> Result<Option<EntityNode>, CoreError> {
        self.backing.find_entity_by_name(group_id, name).await
    }

    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing.save_episodic_edge(edge).await?;
        self.persist_if_configured()
    }

    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing.save_entity_edge(edge).await?;
        self.persist_if_configured()
    }

    async fn get_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityEdge>, CoreError> {
        self.backing.get_entity_edge(group_id, uuid).await
    }

    async fn get_entity_edges(
        &self,
        group_id: &str,
        node_uuid: Uuid,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        self.backing.get_entity_edges(group_id, node_uuid).await
    }

    async fn find_edges_between(
        &self,
        group_id: &str,
        source_uuid: Uuid,
        target_uuid: Uuid,
        name: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        self.backing
            .find_edges_between(group_id, source_uuid, target_uuid, name)
            .await
    }

    async fn invalidate_edge(
        &self,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing
            .invalidate_edge(group_id, edge_uuid, invalid_at, expired_at)
            .await?;
        self.persist_if_configured()
    }

    async fn search_edges_text(
        &self,
        group_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        if !self.config.enable_fulltext_search {
            return Ok(Vec::new());
        }
        self.backing.search_edges_text(group_id, query, limit).await
    }

    async fn search_edges_vector(
        &self,
        group_id: &str,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError> {
        if !self.config.enable_vector_search {
            return Ok(Vec::new());
        }
        self.backing
            .search_edges_vector(group_id, embedding, limit)
            .await
    }

    async fn get_subgraph(
        &self,
        group_id: &str,
        center_uuid: Uuid,
        max_hops: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError> {
        if !self.config.enable_graph_traversal {
            return Ok(Subgraph {
                group_id: group_id.to_string(),
                nodes: Vec::new(),
                edges: Vec::new(),
                episodes: Vec::new(),
            });
        }
        self.backing
            .get_subgraph(group_id, center_uuid, max_hops, as_of)
            .await
    }

    async fn list_entities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EntityNode>, CoreError> {
        self.backing.list_entities(group_id, limit).await
    }

    async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        let deleted = self.backing.delete_episode(group_id, uuid).await?;
        if deleted {
            self.persist_if_configured()?;
        }
        Ok(deleted)
    }

    async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        let count = self
            .backing
            .delete_entity_edges_by_type(group_id, edge_name)
            .await?;
        if count > 0 {
            self.persist_if_configured()?;
        }
        Ok(count)
    }

    async fn delete_group(&self, group_id: &str) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing.delete_group(group_id).await?;
        self.persist_if_configured()
    }

    async fn save_community(&self, community: &CommunityNode) -> Result<(), CoreError> {
        if self.config.read_only {
            return Err(CoreError::Driver("grafeo driver is read-only".to_string()));
        }
        self.backing.save_community(community).await?;
        self.persist_if_configured()
    }

    async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError> {
        self.backing.list_communities(group_id, limit).await
    }
}

/// Isolated module for direct `grafeo-core` storage bindings.
///
/// TODO: Wire `grafeo::Database` / `grafeo-engine` once the high-level Grafeo embedded
/// engine crate (matching `rustc 1.99.1` MSRV) is added to the workspace.
#[cfg(feature = "experimental-grafeo-core")]
pub mod experimental_grafeo_core {
    pub use grafeo_core::{ChunkedAdjacency, Edge, Node, RowGroupStore};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_flags_reflect_config() {
        let driver = GrafeoDriver::open(GrafeoConfig {
            enable_vector_search: false,
            enable_fulltext_search: true,
            enable_graph_traversal: false,
            ..Default::default()
        })
        .unwrap();

        let caps = driver.capabilities();
        assert_eq!(caps.driver_name, "grafeo");
        assert!(!caps.supports_vector_search);
        assert!(caps.supports_fulltext_search);
        assert!(!caps.supports_graph_traversal);
    }
}
