use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use dashmap::DashMap;
use tokio::sync::{Mutex, OwnedMutexGuard, Semaphore};
use uuid::Uuid;

use crate::driver::GraphDriver;
use crate::error::CoreError;
use crate::llm::{ExtractedEntity, LlmClient};
use crate::ontology::OntologySchema;
use crate::types::{
    BuildCommunitiesResult, CommunityNode, EntityEdge, EntityNode, EpisodeInput,
    EpisodeSearchResult, EpisodicEdge, EpisodicNode, IngestResult, NodeSearchResult, ScoredFact,
    SearchQuery, Subgraph,
};

const DEFAULT_TENANT: &str = "default";
const DEFAULT_RRF_K: f32 = 60.0;

type ScopeTuple = (String, String);
type IdempotencyKey = (String, String, Uuid);

/// Concurrency pacing and community-detection configuration for [`TemporalEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// Maximum concurrent LLM extraction / contradiction calls (default `4`).
    pub max_concurrent_extractions: usize,
    /// Maximum concurrent LLM embedding calls (default `8`).
    pub max_concurrent_embeddings: usize,
    /// Maximum label-propagation sweeps for [`TemporalEngine::build_communities`] (default `10`).
    pub community_max_sweeps: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_concurrent_extractions: 4,
            max_concurrent_embeddings: 8,
            community_max_sweeps: 10,
        }
    }
}

/// Transport-free bi-temporal knowledge graph engine.
///
/// Coordinates entity/fact extraction via [`LlmClient`], persistence via [`GraphDriver`],
/// per-`(tenant_id, group_id)` write serialization, episode-UUID idempotency,
/// contradiction-driven edge invalidation, and RRF + `as_of` point-in-time search.
pub struct TemporalEngine<D: GraphDriver, L: LlmClient> {
    driver: Arc<D>,
    llm: Arc<L>,
    config: EngineConfig,
    ontology: Option<OntologySchema>,
    extraction_sem: Arc<Semaphore>,
    embedding_sem: Arc<Semaphore>,
    write_locks: DashMap<ScopeTuple, Arc<Mutex<()>>>,
    idempotency_cache: DashMap<IdempotencyKey, IngestResult>,
}

impl<D: GraphDriver, L: LlmClient> TemporalEngine<D, L> {
    /// Creates a new [`TemporalEngine`] backed by `driver` and `llm` with default [`EngineConfig`].
    pub fn new(driver: Arc<D>, llm: Arc<L>) -> Self {
        Self::with_config(driver, llm, EngineConfig::default(), None)
    }

    /// Creates a new [`TemporalEngine`] with explicit [`EngineConfig`] and optional [`OntologySchema`].
    pub fn with_config(
        driver: Arc<D>,
        llm: Arc<L>,
        config: EngineConfig,
        ontology: Option<OntologySchema>,
    ) -> Self {
        let extraction_permits = config.max_concurrent_extractions.max(1);
        let embedding_permits = config.max_concurrent_embeddings.max(1);
        Self {
            driver,
            llm,
            config,
            ontology,
            extraction_sem: Arc::new(Semaphore::new(extraction_permits)),
            embedding_sem: Arc::new(Semaphore::new(embedding_permits)),
            write_locks: DashMap::new(),
            idempotency_cache: DashMap::new(),
        }
    }

    /// Returns the active [`EngineConfig`].
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Returns the configured [`OntologySchema`], if any.
    pub fn ontology(&self) -> Option<&OntologySchema> {
        self.ontology.as_ref()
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

        let existing_entities = self.driver.list_entities(&group_id, 1000).await?;
        let extraction = {
            let _permit = self
                .extraction_sem
                .acquire()
                .await
                .map_err(|e| CoreError::Driver(format!("extraction semaphore closed: {e}")))?;
            self.llm
                .extract_episode(&episode, &existing_entities)
                .await?
        };
        if let Some(ref ontology) = self.ontology {
            ontology.validate_extraction(&extraction)?;
        }

        let mut entity_map: HashMap<String, EntityNode> = HashMap::new();
        for extracted in &extraction.entities {
            let entity = self
                .resolve_or_create_entity(
                    &group_id,
                    extracted,
                    &existing_entities,
                    input.reference_time,
                    now,
                )
                .await?;
            entity_map.insert(normalize_entity_name(&entity.name), entity);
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
                    &existing_entities,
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
                    &existing_entities,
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
                            existing.invalid_at.is_none_or(|inv| inv > new_valid_at);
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
        tracing::info!(
            group_id = %result.group_id,
            episode_uuid = %result.episode_uuid,
            entities = result.entities_processed,
            edges_created = result.edges_created,
            edges_invalidated = result.edges_invalidated,
            "episode ingested"
        );
        Ok(result)
    }

    /// Bounded batch episode ingestion preserving input order, per-episode UUID
    /// idempotency, provenance links, and LLM/embedding semaphore pacing.
    pub async fn ingest_episodes_batch(
        &self,
        inputs: Vec<EpisodeInput>,
    ) -> Result<Vec<IngestResult>, CoreError> {
        let mut results = Vec::with_capacity(inputs.len());
        for input in inputs {
            results.push(self.ingest_episode(input).await?);
        }
        Ok(results)
    }

    async fn resolve_or_create_entity(
        &self,
        group_id: &str,
        extracted: &ExtractedEntity,
        existing_entities: &[EntityNode],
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

        // Exact-match deduplication fast path: normalized (lowercase + collapsed whitespace)
        let norm = normalize_entity_name(&extracted.name);
        if let Some(existing) = existing_entities
            .iter()
            .find(|e| normalize_entity_name(&e.name) == norm)
        {
            return Ok(existing.clone());
        }

        let name_embedding = {
            let _permit = self
                .embedding_sem
                .acquire()
                .await
                .map_err(|e| CoreError::Driver(format!("embedding semaphore closed: {e}")))?;
            self.llm.embed(&extracted.name).await?
        };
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

    #[allow(clippy::too_many_arguments)]
    async fn ensure_entity_for_edge(
        &self,
        group_id: &str,
        name: &str,
        existing_entities: &[EntityNode],
        entity_map: &mut HashMap<String, EntityNode>,
        valid_at: DateTime<Utc>,
        now: DateTime<Utc>,
        episode_uuid: Uuid,
    ) -> Result<EntityNode, CoreError> {
        let key = normalize_entity_name(name);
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
            .resolve_or_create_entity(group_id, &extracted, existing_entities, valid_at, now)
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
            .await?;
        tracing::info!(group_id = %group_id, edge_uuid = %edge_uuid, "edge invalidated");
        Ok(())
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
        tracing::info!(group_id = %query.group_id, limit = query.limit, "executing bi-temporal search");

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

    /// Returns an [`EpisodicNode`] and all [`EntityEdge`]s referencing it in `episodes`.
    pub async fn get_episode_provenance(
        &self,
        group_id: &str,
        episode_uuid: Uuid,
    ) -> Result<(Option<EpisodicNode>, Vec<EntityEdge>), CoreError> {
        let ep = self.driver.get_episode(group_id, episode_uuid).await?;
        let Some(ref episode) = ep else {
            return Ok((None, Vec::new()));
        };
        let mut edges = Vec::new();
        for edge_uuid in &episode.entity_edges {
            if let Some(edge) = self.driver.get_entity_edge(group_id, *edge_uuid).await? {
                edges.push(edge);
            }
        }
        Ok((ep, edges))
    }

    /// Updates an [`EpisodicNode`] by `group_id` and `uuid`.
    pub async fn update_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
        name: Option<String>,
        content: Option<String>,
        reference_time: Option<DateTime<Utc>>,
    ) -> Result<EpisodicNode, CoreError> {
        let mut ep = self
            .driver
            .get_episode(group_id, uuid)
            .await?
            .ok_or_else(|| CoreError::NotFound {
                kind: "episode",
                group_id: group_id.to_string(),
                uuid,
            })?;
        if let Some(n) = name {
            ep.name = n;
        }
        if let Some(c) = content {
            ep.content = c;
        }
        if let Some(t) = reference_time {
            ep.valid_at = t;
        }
        self.driver.save_episode(&ep).await?;
        Ok(ep)
    }

    /// Updates an [`EntityNode`] by `group_id` and `uuid`, regenerating `name_embedding` if `name` changes.
    pub async fn update_entity(
        &self,
        group_id: &str,
        uuid: Uuid,
        name: Option<String>,
        labels: Option<Vec<String>>,
        summary: Option<String>,
        attributes: Option<serde_json::Value>,
    ) -> Result<EntityNode, CoreError> {
        let mut entity = self
            .driver
            .get_entity(group_id, uuid)
            .await?
            .ok_or_else(|| CoreError::NotFound {
                kind: "entity",
                group_id: group_id.to_string(),
                uuid,
            })?;
        if let Some(n) = name
            && n != entity.name
        {
            let _permit = self
                .embedding_sem
                .acquire()
                .await
                .map_err(|e| CoreError::Driver(format!("embedding semaphore closed: {e}")))?;
            entity.name_embedding = self.llm.embed(&n).await?;
            entity.name = n;
        }
        if let Some(l) = labels {
            entity.labels = l;
        }
        if let Some(s) = summary {
            entity.summary = s;
        }
        if let Some(a) = attributes {
            entity.attributes = a;
        }
        self.driver.save_entity(&entity).await?;
        Ok(entity)
    }

    /// Updates an [`EntityEdge`] by `group_id` and `uuid`, regenerating `fact_embedding` if `fact` changes.
    pub async fn update_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
        name: Option<String>,
        fact: Option<String>,
        attributes: Option<serde_json::Value>,
    ) -> Result<EntityEdge, CoreError> {
        let mut edge = self
            .driver
            .get_entity_edge(group_id, uuid)
            .await?
            .ok_or_else(|| CoreError::NotFound {
                kind: "entity_edge",
                group_id: group_id.to_string(),
                uuid,
            })?;
        if let Some(n) = name {
            edge.name = n;
        }
        if let Some(f) = fact
            && f != edge.fact
        {
            let _permit = self
                .embedding_sem
                .acquire()
                .await
                .map_err(|e| CoreError::Driver(format!("embedding semaphore closed: {e}")))?;
            edge.fact_embedding = self.llm.embed(&f).await?;
            edge.fact = f;
        }
        if let Some(a) = attributes {
            edge.attributes = a;
        }
        self.driver.save_entity_edge(&edge).await?;
        Ok(edge)
    }

    /// Deletes a single episode by `group_id` and `uuid` and clears any cached idempotency entry.
    pub async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError> {
        self.idempotency_cache
            .retain(|(_, g, u), _| !(g == group_id && *u == uuid));
        self.driver.delete_episode(group_id, uuid).await
    }

    /// Deletes all [`EntityEdge`]s matching `edge_name` in `group_id`.
    pub async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError> {
        self.driver
            .delete_entity_edges_by_type(group_id, edge_name)
            .await
    }

    /// Purges all records in `group_id`.
    pub async fn delete_group(&self, group_id: &str) -> Result<(), CoreError> {
        self.idempotency_cache.retain(|(_, g, _), _| g != group_id);
        self.driver.delete_group(group_id).await
    }

    /// Directly adds a `(source, relation, target)` fact triplet to `group_id`,
    /// resolving or creating both endpoint entities and computing embeddings.
    pub async fn add_triplet(
        &self,
        group_id: &str,
        source_name: &str,
        target_name: &str,
        relation_name: &str,
        fact: &str,
        valid_at: Option<DateTime<Utc>>,
    ) -> Result<EntityEdge, CoreError> {
        if group_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "group_id must not be empty".to_string(),
            ));
        }
        let _guard = self.acquire_write_lock(DEFAULT_TENANT, group_id).await;
        let now = Utc::now();
        let edge_valid_at = valid_at.unwrap_or(now);
        let existing_entities = self.driver.list_entities(group_id, 1000).await?;

        let src_extracted = ExtractedEntity {
            name: source_name.to_string(),
            labels: vec!["Entity".to_string()],
            summary: String::new(),
            attributes: serde_json::Value::Object(serde_json::Map::new()),
        };
        let src = self
            .resolve_or_create_entity(
                group_id,
                &src_extracted,
                &existing_entities,
                edge_valid_at,
                now,
            )
            .await?;

        let dst_extracted = ExtractedEntity {
            name: target_name.to_string(),
            labels: vec!["Entity".to_string()],
            summary: String::new(),
            attributes: serde_json::Value::Object(serde_json::Map::new()),
        };
        let dst = self
            .resolve_or_create_entity(
                group_id,
                &dst_extracted,
                &existing_entities,
                edge_valid_at,
                now,
            )
            .await?;

        let fact_embedding = {
            let _permit = self
                .embedding_sem
                .acquire()
                .await
                .map_err(|e| CoreError::Driver(format!("embedding semaphore closed: {e}")))?;
            self.llm.embed(fact).await?
        };

        let edge = EntityEdge {
            uuid: Uuid::new_v4(),
            group_id: group_id.to_string(),
            source_node_uuid: src.uuid,
            target_node_uuid: dst.uuid,
            name: relation_name.to_string(),
            fact: fact.to_string(),
            fact_embedding,
            episodes: Vec::new(),
            attributes: serde_json::Value::Object(serde_json::Map::new()),
            valid_at: edge_valid_at,
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        self.driver.save_entity_edge(&edge).await?;
        Ok(edge)
    }

    /// Clears all data strictly for the specified `group_ids` without affecting other groups.
    pub async fn clear_data(&self, group_ids: &[String]) -> Result<(), CoreError> {
        for group_id in group_ids {
            if group_id.trim().is_empty() {
                return Err(CoreError::InvalidInput(
                    "group_id must not be empty".to_string(),
                ));
            }
            self.delete_group(group_id).await?;
        }
        Ok(())
    }

    /// Dedicated edge search surface (expands `edge_names` via configured [`OntologySchema`]).
    pub async fn search_edges(&self, mut query: SearchQuery) -> Result<Vec<ScoredFact>, CoreError> {
        if let Some(ref ontology) = self.ontology
            && !query.edge_names.is_empty()
        {
            let mut expanded = Vec::new();
            for name in &query.edge_names {
                expanded.extend(ontology.expand_edge_type(name));
            }
            query.edge_names = expanded;
        }
        self.search(query).await
    }

    /// Dedicated entity-node search surface with optional ontology parent-type expansion.
    pub async fn search_nodes(
        &self,
        group_id: &str,
        query: &str,
        labels: &[String],
        limit: usize,
    ) -> Result<Vec<NodeSearchResult>, CoreError> {
        if group_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "group_id must not be empty".to_string(),
            ));
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        let expanded_labels: Vec<String> = if let Some(ref ontology) = self.ontology {
            labels
                .iter()
                .flat_map(|l| ontology.expand_entity_type(l))
                .collect()
        } else {
            labels.to_vec()
        };

        let tokens: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_lowercase())
            .collect();

        let entities = self.driver.list_entities(group_id, 1000).await?;
        let mut results: Vec<NodeSearchResult> = entities
            .into_iter()
            .filter(|e| {
                expanded_labels.is_empty()
                    || e.labels
                        .iter()
                        .any(|l| expanded_labels.iter().any(|x| x == l))
            })
            .filter_map(|e| {
                if tokens.is_empty() {
                    return Some(NodeSearchResult {
                        entity: e,
                        score: 1.0,
                    });
                }
                let hay = format!("{} {}", e.name, e.summary).to_lowercase();
                let hits = tokens.iter().filter(|t| hay.contains(t.as_str())).count();
                if hits > 0 {
                    Some(NodeSearchResult {
                        entity: e,
                        score: hits as f32 / tokens.len() as f32,
                    })
                } else {
                    None
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.entity.uuid.cmp(&b.entity.uuid))
        });
        results.truncate(limit);
        Ok(results)
    }

    /// Dedicated episode search surface.
    pub async fn search_episodes(
        &self,
        group_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<EpisodeSearchResult>, CoreError> {
        if group_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "group_id must not be empty".to_string(),
            ));
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        let tokens: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_lowercase())
            .collect();

        let episodes = self.driver.list_episodes(group_id, 1000).await?;
        let mut results: Vec<EpisodeSearchResult> = episodes
            .into_iter()
            .filter_map(|ep| {
                if tokens.is_empty() {
                    return Some(EpisodeSearchResult {
                        episode: ep,
                        score: 1.0,
                    });
                }
                let hay = format!("{} {}", ep.name, ep.content).to_lowercase();
                let hits = tokens.iter().filter(|t| hay.contains(t.as_str())).count();
                if hits > 0 {
                    Some(EpisodeSearchResult {
                        episode: ep,
                        score: hits as f32 / tokens.len() as f32,
                    })
                } else {
                    None
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.episode.valid_at.cmp(&a.episode.valid_at))
                .then_with(|| a.episode.uuid.cmp(&b.episode.uuid))
        });
        results.truncate(limit);
        Ok(results)
    }

    /// Explicitly builds communities for `group_ids` using bounded label propagation.
    ///
    /// Caps sweeps at `config.community_max_sweeps` and logs a `tracing::warn!` if
    /// label propagation does not converge within the sweep budget.
    pub async fn build_communities(
        &self,
        group_ids: &[String],
    ) -> Result<BuildCommunitiesResult, CoreError> {
        let max_sweeps = self.config.community_max_sweeps.max(1);
        let mut total_created = 0usize;
        let mut total_sweeps = 0usize;
        let mut all_converged = true;

        for group_id in group_ids {
            let entities = self.driver.list_entities(group_id, 10_000).await?;
            if entities.is_empty() {
                continue;
            }
            let entity_map: HashMap<Uuid, EntityNode> =
                entities.iter().map(|e| (e.uuid, e.clone())).collect();

            let mut adj: HashMap<Uuid, Vec<Uuid>> = HashMap::new();
            for entity in &entities {
                let edges = self.driver.get_entity_edges(group_id, entity.uuid).await?;
                for edge in edges {
                    if edge.invalid_at.is_none() && edge.expired_at.is_none() {
                        adj.entry(edge.source_node_uuid)
                            .or_default()
                            .push(edge.target_node_uuid);
                        adj.entry(edge.target_node_uuid)
                            .or_default()
                            .push(edge.source_node_uuid);
                    }
                }
            }

            let mut labels: BTreeMap<Uuid, Uuid> =
                entities.iter().map(|e| (e.uuid, e.uuid)).collect();
            let mut converged = false;
            let mut sweeps_run = 0usize;

            for _ in 0..max_sweeps {
                sweeps_run += 1;
                let mut changed = false;
                let keys: Vec<Uuid> = labels.keys().copied().collect();
                for node_id in keys {
                    let Some(neighbors) = adj.get(&node_id) else {
                        continue;
                    };
                    if neighbors.is_empty() {
                        continue;
                    }
                    let mut counts: BTreeMap<Uuid, usize> = BTreeMap::new();
                    for n in neighbors {
                        if let Some(&lbl) = labels.get(n) {
                            *counts.entry(lbl).or_insert(0) += 1;
                        }
                    }
                    if let Some((&best_lbl, _)) = counts
                        .iter()
                        .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
                        && labels.get(&node_id) != Some(&best_lbl)
                    {
                        labels.insert(node_id, best_lbl);
                        changed = true;
                    }
                }
                if !changed {
                    converged = true;
                    break;
                }
            }

            total_sweeps = total_sweeps.max(sweeps_run);
            if !converged {
                all_converged = false;
                tracing::warn!(
                    group_id = %group_id,
                    max_sweeps,
                    "community label propagation did not converge within sweep cap"
                );
            }

            let mut grouped: BTreeMap<Uuid, Vec<Uuid>> = BTreeMap::new();
            for (entity_id, comm_lbl) in labels {
                grouped.entry(comm_lbl).or_default().push(entity_id);
            }

            let now = Utc::now();
            let mut batch = Vec::with_capacity(grouped.len());
            for (idx, (_lbl, mut members)) in grouped.into_iter().enumerate() {
                members.sort();
                let member_names: Vec<String> = members
                    .iter()
                    .filter_map(|id| entity_map.get(id).map(|e| e.name.clone()))
                    .collect();
                batch.push(CommunityNode {
                    uuid: Uuid::new_v4(),
                    group_id: group_id.clone(),
                    name: format!("Community-{}", idx + 1),
                    summary: format!("Members: {}", member_names.join(", ")),
                    member_entity_uuids: members,
                    created_at: now,
                });
                total_created += 1;
            }
            self.driver.save_communities_batch(&batch).await?;
        }

        Ok(BuildCommunitiesResult {
            group_ids: group_ids.to_vec(),
            communities_created: total_created,
            sweeps: total_sweeps,
            converged: all_converged,
        })
    }

    /// Lists persisted [`CommunityNode`]s for `group_id`.
    pub async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError> {
        self.driver.list_communities(group_id, limit).await
    }
}

fn normalize_entity_name(name: &str) -> String {
    name.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}
