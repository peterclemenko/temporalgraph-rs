use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::driver::{DriverCapabilities, GraphDriver};
use crate::error::CoreError;
use crate::types::{CommunityNode, EntityEdge, EntityNode, EpisodicEdge, EpisodicNode, Subgraph};

#[derive(Default, Serialize, Deserialize)]
struct GroupStore {
    episodes: HashMap<Uuid, EpisodicNode>,
    entities: HashMap<Uuid, EntityNode>,
    episodic_edges: HashMap<Uuid, EpisodicEdge>,
    entity_edges: HashMap<Uuid, EntityEdge>,
    #[serde(default)]
    communities: HashMap<Uuid, CommunityNode>,
}

/// Deterministic in-memory [`GraphDriver`] implementation for testing and embedded use.
#[derive(Default)]
pub struct InMemoryGraphDriver {
    groups: DashMap<String, GroupStore>,
}

impl InMemoryGraphDriver {
    /// Creates a new empty [`InMemoryGraphDriver`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Serializes the entire in-memory store to JSON bytes for snapshot persistence.
    pub fn export_snapshot_json(&self) -> Result<Vec<u8>, CoreError> {
        let map: HashMap<String, &GroupStore> = HashMap::new();
        let _ = map;
        let snapshot: HashMap<String, GroupStoreSnapshot> = self
            .groups
            .iter()
            .map(|entry| {
                let g = entry.value();
                (
                    entry.key().clone(),
                    GroupStoreSnapshot {
                        episodes: g.episodes.clone(),
                        entities: g.entities.clone(),
                        episodic_edges: g.episodic_edges.clone(),
                        entity_edges: g.entity_edges.clone(),
                        communities: g.communities.clone(),
                    },
                )
            })
            .collect();
        serde_json::to_vec(&snapshot).map_err(CoreError::from)
    }

    /// Restores an [`InMemoryGraphDriver`] from JSON bytes produced by [`Self::export_snapshot_json`].
    pub fn from_snapshot_json(bytes: &[u8]) -> Result<Self, CoreError> {
        let snapshot: HashMap<String, GroupStoreSnapshot> = serde_json::from_slice(bytes)?;
        let groups = DashMap::new();
        for (k, v) in snapshot {
            groups.insert(
                k,
                GroupStore {
                    episodes: v.episodes,
                    entities: v.entities,
                    episodic_edges: v.episodic_edges,
                    entity_edges: v.entity_edges,
                    communities: v.communities,
                },
            );
        }
        Ok(Self { groups })
    }

    /// Returns the total number of stored [`EntityEdge`]s in `group_id` (including invalidated).
    pub fn total_entity_edges(&self, group_id: &str) -> usize {
        self.groups
            .get(group_id)
            .map_or(0, |g| g.entity_edges.len())
    }
}

#[derive(Serialize, Deserialize)]
struct GroupStoreSnapshot {
    episodes: HashMap<Uuid, EpisodicNode>,
    entities: HashMap<Uuid, EntityNode>,
    episodic_edges: HashMap<Uuid, EpisodicEdge>,
    entity_edges: HashMap<Uuid, EntityEdge>,
    #[serde(default)]
    communities: HashMap<Uuid, CommunityNode>,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect()
}

#[async_trait]
impl GraphDriver for InMemoryGraphDriver {
    fn capabilities(&self) -> DriverCapabilities {
        DriverCapabilities {
            driver_name: "in-memory".to_string(),
            supports_vector_search: true,
            supports_fulltext_search: true,
            supports_graph_traversal: true,
            supports_transactions: false,
            supports_batch_writes: false,
            max_embedding_dims: None,
        }
    }

    async fn health_check(&self) -> Result<(), CoreError> {
        Ok(())
    }

    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError> {
        let mut group = self.groups.entry(episode.group_id.clone()).or_default();
        group.episodes.insert(episode.uuid, episode.clone());
        Ok(())
    }

    async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError> {
        Ok(self
            .groups
            .get(group_id)
            .and_then(|g| g.episodes.get(&uuid).cloned()))
    }

    async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError> {
        let mut eps: Vec<EpisodicNode> = self
            .groups
            .get(group_id)
            .map(|g| g.episodes.values().cloned().collect())
            .unwrap_or_default();
        eps.sort_by(|a, b| {
            b.valid_at
                .cmp(&a.valid_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });
        eps.truncate(limit);
        Ok(eps)
    }

    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError> {
        let mut group = self.groups.entry(entity.group_id.clone()).or_default();
        group.entities.insert(entity.uuid, entity.clone());
        Ok(())
    }

    async fn get_entity(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityNode>, CoreError> {
        Ok(self
            .groups
            .get(group_id)
            .and_then(|g| g.entities.get(&uuid).cloned()))
    }

    async fn find_entity_by_name(
        &self,
        group_id: &str,
        name: &str,
    ) -> Result<Option<EntityNode>, CoreError> {
        let target = name.to_lowercase();
        let Some(group) = self.groups.get(group_id) else {
            return Ok(None);
        };
        let mut matches: Vec<EntityNode> = group
            .entities
            .values()
            .filter(|e| e.name.to_lowercase() == target)
            .cloned()
            .collect();
        matches.sort_by_key(|e| e.uuid);
        Ok(matches.into_iter().next())
    }

    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError> {
        let mut group = self.groups.entry(edge.group_id.clone()).or_default();
        group.episodic_edges.insert(edge.uuid, edge.clone());
        Ok(())
    }

    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError> {
        let mut group = self.groups.entry(edge.group_id.clone()).or_default();
        group.entity_edges.insert(edge.uuid, edge.clone());
        Ok(())
    }

    async fn get_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityEdge>, CoreError> {
        Ok(self
            .groups
            .get(group_id)
            .and_then(|g| g.entity_edges.get(&uuid).cloned()))
    }

    async fn get_entity_edges(
        &self,
        group_id: &str,
        node_uuid: Uuid,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let mut edges: Vec<EntityEdge> = self
            .groups
            .get(group_id)
            .map(|g| {
                g.entity_edges
                    .values()
                    .filter(|e| e.source_node_uuid == node_uuid || e.target_node_uuid == node_uuid)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        edges.sort_by(|a, b| {
            b.valid_at
                .cmp(&a.valid_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });
        Ok(edges)
    }

    async fn find_edges_between(
        &self,
        group_id: &str,
        source_uuid: Uuid,
        target_uuid: Uuid,
        name: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let mut edges: Vec<EntityEdge> = self
            .groups
            .get(group_id)
            .map(|g| {
                g.entity_edges
                    .values()
                    .filter(|e| {
                        e.source_node_uuid == source_uuid
                            && e.target_node_uuid == target_uuid
                            && name.is_none_or(|n| e.name == n)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        edges.sort_by(|a, b| {
            a.valid_at
                .cmp(&b.valid_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });
        Ok(edges)
    }

    async fn invalidate_edge(
        &self,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        let mut group = self
            .groups
            .get_mut(group_id)
            .ok_or_else(|| CoreError::NotFound {
                kind: "entity_edge",
                group_id: group_id.to_string(),
                uuid: edge_uuid,
            })?;
        let edge = group
            .entity_edges
            .get_mut(&edge_uuid)
            .ok_or_else(|| CoreError::NotFound {
                kind: "entity_edge",
                group_id: group_id.to_string(),
                uuid: edge_uuid,
            })?;
        edge.invalid_at = Some(invalid_at);
        edge.expired_at = Some(expired_at);
        Ok(())
    }

    async fn search_edges_text(
        &self,
        group_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let Some(group) = self.groups.get(group_id) else {
            return Ok(Vec::new());
        };
        let query_tokens: HashSet<String> = tokenize(query).into_iter().collect();
        let mut scored: Vec<(usize, EntityEdge)> = group
            .entity_edges
            .values()
            .filter_map(|edge| {
                if query_tokens.is_empty() {
                    return Some((1, edge.clone()));
                }
                let fact_tokens: HashSet<String> = tokenize(&edge.fact)
                    .into_iter()
                    .chain(tokenize(&edge.name))
                    .collect();
                let overlap = query_tokens.intersection(&fact_tokens).count();
                if overlap > 0 {
                    Some((overlap, edge.clone()))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.valid_at.cmp(&a.1.valid_at))
                .then_with(|| a.1.uuid.cmp(&b.1.uuid))
        });
        scored.truncate(limit);
        Ok(scored.into_iter().map(|(_, e)| e).collect())
    }

    async fn search_edges_vector(
        &self,
        group_id: &str,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError> {
        let Some(group) = self.groups.get(group_id) else {
            return Ok(Vec::new());
        };
        let mut scored: Vec<(EntityEdge, f32)> = group
            .entity_edges
            .values()
            .filter_map(|edge| {
                let emb = edge.fact_embedding.as_ref()?;
                let sim = cosine_similarity(embedding, emb);
                Some((edge.clone(), sim))
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.0.valid_at.cmp(&a.0.valid_at))
                .then_with(|| a.0.uuid.cmp(&b.0.uuid))
        });
        scored.truncate(limit);
        Ok(scored)
    }

    async fn get_subgraph(
        &self,
        group_id: &str,
        center_uuid: Uuid,
        max_hops: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError> {
        let Some(group) = self.groups.get(group_id) else {
            return Ok(Subgraph {
                group_id: group_id.to_string(),
                nodes: Vec::new(),
                edges: Vec::new(),
                episodes: Vec::new(),
            });
        };

        let mut visited_nodes: BTreeSet<Uuid> = BTreeSet::new();
        let mut collected_edges: HashMap<Uuid, EntityEdge> = HashMap::new();
        let mut queue: VecDeque<(Uuid, usize)> = VecDeque::new();

        if group.entities.contains_key(&center_uuid) {
            visited_nodes.insert(center_uuid);
            if max_hops > 0 {
                queue.push_back((center_uuid, 0));
            }
        }

        let hops = max_hops.clamp(1, 8);
        while let Some((current_uuid, depth)) = queue.pop_front() {
            if depth >= hops {
                continue;
            }
            for edge in group.entity_edges.values() {
                if !edge.matches_temporal(as_of, None, false) {
                    continue;
                }
                let neighbor = if edge.source_node_uuid == current_uuid {
                    Some(edge.target_node_uuid)
                } else if edge.target_node_uuid == current_uuid {
                    Some(edge.source_node_uuid)
                } else {
                    None
                };

                if let Some(next_uuid) = neighbor {
                    collected_edges.insert(edge.uuid, edge.clone());
                    if visited_nodes.insert(next_uuid) {
                        queue.push_back((next_uuid, depth + 1));
                    }
                }
            }
        }

        let mut nodes: Vec<EntityNode> = visited_nodes
            .iter()
            .filter_map(|id| group.entities.get(id).cloned())
            .collect();
        nodes.sort_by_key(|n| n.uuid);

        let mut edges: Vec<EntityEdge> = collected_edges.into_values().collect();
        edges.sort_by(|a, b| {
            b.valid_at
                .cmp(&a.valid_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });

        let episode_ids: BTreeSet<Uuid> = edges
            .iter()
            .flat_map(|e| e.episodes.iter().copied())
            .collect();
        let mut episodes: Vec<EpisodicNode> = episode_ids
            .iter()
            .filter_map(|id| group.episodes.get(id).cloned())
            .collect();
        episodes.sort_by(|a, b| {
            b.valid_at
                .cmp(&a.valid_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });

        Ok(Subgraph {
            group_id: group_id.to_string(),
            nodes,
            edges,
            episodes,
        })
    }

    async fn list_entities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EntityNode>, CoreError> {
        let mut nodes: Vec<EntityNode> = self
            .groups
            .get(group_id)
            .map(|g| g.entities.values().cloned().collect())
            .unwrap_or_default();
        nodes.sort_by_key(|n| n.uuid);
        nodes.truncate(limit);
        Ok(nodes)
    }

    async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError> {
        let Some(mut group) = self.groups.get_mut(group_id) else {
            return Ok(false);
        };
        let removed = group.episodes.remove(&uuid).is_some();
        if removed {
            group
                .episodic_edges
                .retain(|_, e| e.source_node_uuid != uuid);
        }
        Ok(removed)
    }

    async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError> {
        let Some(mut group) = self.groups.get_mut(group_id) else {
            return Ok(0);
        };
        let before = group.entity_edges.len();
        group.entity_edges.retain(|_, e| e.name != edge_name);
        Ok(before - group.entity_edges.len())
    }

    async fn delete_group(&self, group_id: &str) -> Result<(), CoreError> {
        self.groups.remove(group_id);
        Ok(())
    }

    async fn save_community(&self, community: &CommunityNode) -> Result<(), CoreError> {
        let mut group = self.groups.entry(community.group_id.clone()).or_default();
        group.communities.insert(community.uuid, community.clone());
        Ok(())
    }

    async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError> {
        let mut comms: Vec<CommunityNode> = self
            .groups
            .get(group_id)
            .map(|g| g.communities.values().cloned().collect())
            .unwrap_or_default();
        comms.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });
        comms.truncate(limit);
        Ok(comms)
    }
}
