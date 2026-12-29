use std::collections::HashMap;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use dashmap::DashMap;
use tokio::sync::{Mutex, OwnedMutexGuard};
use uuid::Uuid;

use crate::driver::GraphDriver;
use crate::error::CoreError;
use crate::llm::{ExtractedEntity, LlmClient};
use crate::types::{
    EntityEdge, EntityNode, EpisodeInput, EpisodicEdge, EpisodicNode, IngestResult, ScoredFact,
    SearchQuery, Subgraph,
};

const DEFAULT_TENANT: &str = "default";
const DEFAULT_RRF_K: f32 = 60.0;

type ScopeTuple = (String, String);
type IdempotencyKey = (String, String, Uuid);

/// Transport-free bi-temporal knowledge graph engine.
///
/// Coordinates entity/fact extraction via [`LlmClient`], persistence via [`GraphDriver`],
/// per-`(tenant_id, group_id)` write serialization, episode-UUID idempotency,
/// contradiction-driven edge invalidation, and RRF + `as_of` point-in-time search.
pub struct TemporalEngine<D: GraphDriver, L: LlmClient> {
    driver: Arc<D>,
    llm: Arc<L>,
    write_locks: DashMap<ScopeTuple, Arc<Mutex<()>>>,
    idempotency_cache: DashMap<IdempotencyKey, IngestResult>,
}

impl<D: GraphDriver, L: LlmClient> TemporalEngine<D, L> {
    /// Creates a new [`TemporalEngine`] backed by `driver` and `llm`.
    pub fn new(driver: Arc<D>, llm: Arc<L>) -> Self {
        Self {
            driver,
            llm,
            write_locks: DashMap::new(),
            idempotency_cache: DashMap::new(),
        }
    }

    /// Returns a reference to the underlying [`GraphDriver`].
    pub fn driver(&self) -> &D {
        &self.driver
    }

    /// Returns a reference to the underlying [`LlmClient`].
    pub fn llm(&self) -> &L {
        &self.llm
    }

    /// Checks driver health.
    pub async fn health_check(&self) -> Result<(), CoreError> {
        self.driver.health_check().await
    }

    async fn acquire_write_lock(&self, tenant_id: &str, group_id: &str) -> OwnedMutexGuard<()> {
        let key = (tenant_id.to_string(), group_id.to_string());
        let mutex = {
            let entry = self
                .write_locks
                .entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(())));
            Arc::clone(entry.value())
        };
        mutex.lock_owned().await
    }

    /// Ingests an episode into the graph under a per-`(tenant_id, group_id)` write lock.
    ///
    /// - Enforces idempotency by `(tenant_id, group_id, episode.uuid)`.
    /// - Resolves or creates entities and provenance [`EpisodicEdge`]s.
    /// - Detects contradictions against existing edges and invalidates superseded edges
    ///   without hard-deleting them, handling out-of-order episodes cleanly.
    pub async fn ingest_episode(&self, input: EpisodeInput) -> Result<IngestResult, CoreError> {
        if input.group_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "group_id must not be empty".to_string(),
            ));
        }

        let tenant_id = input
            .tenant_id
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_TENANT.to_string());
        let group_id = input.group_id.clone();
        let episode_uuid = input.uuid.unwrap_or_else(Uuid::new_v4);
        let idem_key = (tenant_id.clone(), group_id.clone(), episode_uuid);

        let _guard = self.acquire_write_lock(&tenant_id, &group_id).await;

        if let Some(cached) = self.idempotency_cache.get(&idem_key) {
            let mut res = cached.value().clone();
            res.deduplicated = true;
            return Ok(res);
        }

        if self
            .driver
            .get_episode(&group_id, episode_uuid)
            .await?
            .is_some()
        {
            let res = IngestResult {
                episode_uuid,
                group_id,
                deduplicated: true,
                entities_processed: 0,
                edges_created: 0,
                edges_invalidated: 0,
            };
            self.idempotency_cache.insert(idem_key, res.clone());
            return Ok(res);
        }

        let now = Utc::now();
        let mut episode = EpisodicNode {
            uuid: episode_uuid,
            group_id: group_id.clone(),
            name: input.name,
            source: input.source,
            source_description: input.source_description,
            content: input.content,
            valid_at: input.reference_time,
            invalid_at: None,
            created_at: now,
            expired_at: None,
            entity_edges: Vec::new(),
        };

        let extraction = self.llm.extract_episode(&episode, &[]).await?;

        let mut entity_map: HashMap<String, EntityNode> = HashMap::new();
        for extracted in &extraction.entities {
            let entity = self
                .resolve_or_create_entity(&group_id, extracted, input.reference_time, now)
                .await?;
            entity_map.insert(entity.name.to_lowercase(), entity);
        }

        for entity in entity_map.values() {
            let ep_edge = EpisodicEdge {
                uuid: Uuid::new_v4(),
                group_id: group_id.clone(),
                source_node_uuid: episode.uuid,
                target_node_uuid: entity.uuid,
                valid_at: input.reference_time,
                invalid_at: None,
                created_at: now,
                expired_at: None,
            };
            self.driver.save_episodic_edge(&ep_edge).await?;
        }

        let mut edges_created = 0usize;
        let mut edges_invalidated = 0usize;

        for extracted_edge in &extraction.edges {
            let source_entity = self
                .ensure_entity_for_edge(
                    &group_id,
                    &extracted_edge.source_name,
                    &mut entity_map,
                    input.reference_time,
                    now,
                    episode.uuid,
                )
                .await?;
            let target_entity = self
                .ensure_entity_for_edge(
                    &group_id,
                    &extracted_edge.target_name,
                    &mut entity_map,
                    input.reference_time,
                    now,
                    episode.uuid,
                )
                .await?;

            let new_valid_at = extracted_edge.valid_at.unwrap_or(input.reference_time);
            let mut new_invalid_at = extracted_edge.invalid_at;
            let mut new_expired_at = None;

            let existing_edges = self
                .driver
                .get_entity_edges(&group_id, source_entity.uuid)
                .await?;

            let decision = self
                .llm
                .detect_contradictions(extracted_edge, new_valid_at, &existing_edges)
                .await?;

            for contradicted_uuid in decision.contradicted_edge_uuids {
                if let Some(existing) = existing_edges.iter().find(|e| e.uuid == contradicted_uuid)
                {
                    if existing.valid_at <= new_valid_at {
                        // Normal chronological supersession: invalidate the older fact at new_valid_at.
                        let should_invalidate =
                            existing.invalid_at.map_or(true, |inv| inv > new_valid_at);
                        if should_invalidate {
                            self.driver
                                .invalidate_edge(&group_id, existing.uuid, new_valid_at, now)
                                .await?;
                            edges_invalidated += 1;
                        }
                    } else {
                        // Out-of-order episode: a newer contradicting fact already exists at existing.valid_at.
                        // Clamp the newly inserted historical fact's validity end to existing.valid_at.
                        new_invalid_at = Some(match new_invalid_at {
                            Some(cur) if cur <= existing.valid_at => cur,
                            _ => existing.valid_at,
                        });
                        new_expired_at = Some(now);
                    }
                }
            }

            let fact_embedding = self.llm.embed(&extracted_edge.fact).await?;
            let edge_uuid = Uuid::new_v4();
            let edge = EntityEdge {
                uuid: edge_uuid,
                group_id: group_id.clone(),
                source_node_uuid: source_entity.uuid,
                target_node_uuid: target_entity.uuid,
                name: extracted_edge.relation_name.clone(),
                fact: extracted_edge.fact.clone(),
                fact_embedding,
                episodes: vec![episode.uuid],
                attributes: extracted_edge.attributes.clone(),
                valid_at: new_valid_at,
                invalid_at: new_invalid_at,
                created_at: now,
                expired_at: new_expired_at,
            };

            self.driver.save_entity_edge(&edge).await?;
            episode.entity_edges.push(edge_uuid);
            edges_created += 1;
        }

        self.driver.save_episode(&episode).await?;

        let result = IngestResult {
            episode_uuid: episode.uuid,
            group_id,
            deduplicated: false,
            entities_processed: entity_map.len(),
            edges_created,
            edges_invalidated,
        };
        self.idempotency_cache.insert(idem_key, result.clone());
        Ok(result)
    }

    async fn resolve_or_create_entity(
        &self,
        group_id: &str,
        extracted: &ExtractedEntity,
        valid_at: DateTime<Utc>,
        now: DateTime<Utc>,
    ) -> Result<EntityNode, CoreError> {
        if let Some(existing) = self
            .driver
            .find_entity_by_name(group_id, &extracted.name)
            .await?
        {
            return Ok(existing);
        }

        let name_embedding = self.llm.embed(&extracted.name).await?;
        let entity = EntityNode {
            uuid: Uuid::new_v4(),
            group_id: group_id.to_string(),
            name: extracted.name.clone(),
            labels: extracted.labels.clone(),
            summary: extracted.summary.clone(),
            attributes: extracted.attributes.clone(),
            name_embedding,
            valid_at,
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        self.driver.save_entity(&entity).await?;
        Ok(entity)
    }

    async fn ensure_entity_for_edge(
        &self,
        group_id: &str,
        name: &str,
        entity_map: &mut HashMap<String, EntityNode>,
        valid_at: DateTime<Utc>,
        now: DateTime<Utc>,
        episode_uuid: Uuid,
    ) -> Result<EntityNode, CoreError> {
        let key = name.to_lowercase();
        if let Some(existing) = entity_map.get(&key) {
            return Ok(existing.clone());
        }

        let extracted = ExtractedEntity {
            name: name.to_string(),
            labels: Vec::new(),
            summary: String::new(),
            attributes: serde_json::Value::Object(serde_json::Map::new()),
        };
        let entity = self
            .resolve_or_create_entity(group_id, &extracted, valid_at, now)
            .await?;

        let ep_edge = EpisodicEdge {
            uuid: Uuid::new_v4(),
            group_id: group_id.to_string(),
            source_node_uuid: episode_uuid,
            target_node_uuid: entity.uuid,
            valid_at,
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        self.driver.save_episodic_edge(&ep_edge).await?;
        entity_map.insert(key, entity.clone());
        Ok(entity)
    }

    /// Explicitly invalidates an edge at `invalid_at` without hard-deleting it.
    pub async fn invalidate_edge(
        &self,
        tenant_id: Option<&str>,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        let tenant = tenant_id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_TENANT);
        let _guard = self.acquire_write_lock(tenant, group_id).await;
        self.driver
            .invalidate_edge(group_id, edge_uuid, invalid_at, Utc::now())
            .await
    }

    /// Searches facts in `query.group_id` using Reciprocal Rank Fusion (RRF) across
    /// lexical text search, vector similarity search, and optional graph traversal,
    /// filtered by `as_of` / `tx_as_of` bi-temporal bounds.
    pub async fn search(&self, query: SearchQuery) -> Result<Vec<ScoredFact>, CoreError> {
        if query.group_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "group_id must not be empty".to_string(),
            ));
        }
        if query.limit == 0 {
            return Ok(Vec::new());
        }

        let candidate_limit = (query.limit.saturating_mul(4)).max(20);
        let rrf_k = query.rrf_k.unwrap_or(DEFAULT_RRF_K).max(1.0);
        let caps = self.driver.capabilities();

        // 1. Lexical / text retrieval
        let text_candidates = if caps.supports_fulltext_search || !query.query.trim().is_empty() {
            self.driver
                .search_edges_text(&query.group_id, &query.query, candidate_limit)
                .await?
        } else {
            Vec::new()
        };

        // 2. Vector retrieval
        let vector_candidates = if caps.supports_vector_search {
            let embedding = match &query.query_embedding {
                Some(emb) => Some(emb.clone()),
                None => self.llm.embed(&query.query).await?,
            };
            if let Some(emb) = embedding {
                self.driver
                    .search_edges_vector(&query.group_id, &emb, candidate_limit)
                    .await?
                    .into_iter()
                    .map(|(edge, _score)| edge)
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // 3. Graph traversal retrieval
        let graph_candidates = if caps.supports_graph_traversal {
            if let Some(center) = query.center_node_uuid {
                self.driver
                    .get_subgraph(&query.group_id, center, 2, query.as_of)
                    .await?
                    .edges
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let filter_edge = |edge: &EntityEdge| -> bool {
            if !edge.matches_temporal(query.as_of, query.tx_as_of, query.include_invalid) {
                return false;
            }
            if !query.edge_names.is_empty() && !query.edge_names.iter().any(|n| n == &edge.name) {
                return false;
            }
            true
        };

        struct RrfAccum {
            edge: EntityEdge,
            score: f32,
            rank_text: Option<usize>,
            rank_vector: Option<usize>,
            rank_graph: Option<usize>,
        }

        let mut fused: HashMap<Uuid, RrfAccum> = HashMap::new();

        for (idx, edge) in text_candidates.into_iter().filter(filter_edge).enumerate() {
            let rank = idx + 1;
            let entry = fused.entry(edge.uuid).or_insert_with(|| RrfAccum {
                edge,
                score: 0.0,
                rank_text: None,
                rank_vector: None,
                rank_graph: None,
            });
            if entry.rank_text.is_none() {
                entry.rank_text = Some(rank);
                entry.score += 1.0 / (rrf_k + rank as f32);
            }
        }

        for (idx, edge) in vector_candidates
            .into_iter()
            .filter(filter_edge)
            .enumerate()
        {
            let rank = idx + 1;
            let entry = fused.entry(edge.uuid).or_insert_with(|| RrfAccum {
                edge,
                score: 0.0,
                rank_text: None,
                rank_vector: None,
                rank_graph: None,
            });
            if entry.rank_vector.is_none() {
                entry.rank_vector = Some(rank);
                entry.score += 1.0 / (rrf_k + rank as f32);
            }
        }

        for (idx, edge) in graph_candidates.into_iter().filter(filter_edge).enumerate() {
            let rank = idx + 1;
            let entry = fused.entry(edge.uuid).or_insert_with(|| RrfAccum {
                edge,
                score: 0.0,
                rank_text: None,
                rank_vector: None,
                rank_graph: None,
            });
            if entry.rank_graph.is_none() {
                entry.rank_graph = Some(rank);
                entry.score += 1.0 / (rrf_k + rank as f32);
            }
        }

        let mut ranked: Vec<RrfAccum> = fused.into_values().collect();
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.edge.valid_at.cmp(&a.edge.valid_at))
                .then_with(|| a.edge.uuid.cmp(&b.edge.uuid))
        });
        ranked.truncate(query.limit);

        let mut entity_cache: HashMap<Uuid, Option<EntityNode>> = HashMap::new();
        let mut results = Vec::with_capacity(ranked.len());
        for item in ranked {
            let source_entity = self
                .fetch_entity_cached(
                    &query.group_id,
                    item.edge.source_node_uuid,
                    &mut entity_cache,
                )
                .await?;
            let target_entity = self
                .fetch_entity_cached(
                    &query.group_id,
                    item.edge.target_node_uuid,
                    &mut entity_cache,
                )
                .await?;
            results.push(ScoredFact {
                edge: item.edge,
                score: item.score,
                source_entity,
                target_entity,
                rank_text: item.rank_text,
                rank_vector: item.rank_vector,
                rank_graph: item.rank_graph,
            });
        }

        Ok(results)
    }

    async fn fetch_entity_cached(
        &self,
        group_id: &str,
        uuid: Uuid,
        cache: &mut HashMap<Uuid, Option<EntityNode>>,
    ) -> Result<Option<EntityNode>, CoreError> {
        if let Some(cached) = cache.get(&uuid) {
            return Ok(cached.clone());
        }
        let fetched = self.driver.get_entity(group_id, uuid).await?;
        cache.insert(uuid, fetched.clone());
        Ok(fetched)
    }

    /// Retrieves a localized [`Subgraph`] around `center_uuid` in `group_id`.
    pub async fn get_subgraph(
        &self,
        group_id: &str,
        center_uuid: Uuid,
        max_hops: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError> {
        self.driver
            .get_subgraph(group_id, center_uuid, max_hops, as_of)
            .await
    }

    /// Retrieves an [`EpisodicNode`] by `group_id` and `uuid`.
    pub async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError> {
        self.driver.get_episode(group_id, uuid).await
    }

    /// Lists up to `limit` [`EpisodicNode`]s in `group_id`.
    pub async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError> {
        self.driver.list_episodes(group_id, limit).await
    }
}
