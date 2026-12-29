//! Shared backend contract test suite for [`GraphDriver`] implementations.
//!
//! Available under `#[cfg(any(test, feature = "test-support"))]`.

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, TimeZone, Utc};
use uuid::Uuid;

use crate::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodeInput, EpisodeSource,
    EpisodicNode, ExtractedEdge, ExtractedEntity, ExtractionResult, GraphDriver, LlmClient,
    SearchQuery, TemporalEngine,
};

fn dt(year: i32, month: u32, day: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(year, month, day, 0, 0, 0).unwrap()
}

/// Deterministic mock [`LlmClient`] for contract tests.
///
/// Parses `"<Subject>|<RELATION>|<Object>|<fact>"` lines and treats any existing
/// edge with the same `relation_name` from `source_name` as a contradiction.
pub struct ContractMockLlm<D: GraphDriver> {
    driver: Arc<D>,
    groups: Vec<String>,
    vector_dimensions: usize,
}

impl<D: GraphDriver> ContractMockLlm<D> {
    /// Creates a new [`ContractMockLlm`] scoped to `groups`, sizing embeddings to
    /// `driver.capabilities().max_embedding_dims.unwrap_or(4)`.
    pub fn new(driver: Arc<D>, groups: Vec<String>) -> Self {
        let vector_dimensions = driver.capabilities().max_embedding_dims.unwrap_or(4);
        Self {
            driver,
            groups,
            vector_dimensions,
        }
    }
}

fn deterministic_embedding(text: &str, dims: usize) -> Vec<f32> {
    let lower = text.to_lowercase();
    let base = [
        if lower.contains("acme") { 1.0 } else { 0.0 },
        if lower.contains("globex") { 1.0 } else { 0.0 },
        if lower.contains("alice") { 0.5 } else { 0.0 },
        1.0,
    ];
    let mut out = Vec::with_capacity(dims);
    for i in 0..dims {
        out.push(base.get(i).copied().unwrap_or(0.0));
    }
    out
}

#[async_trait]
impl<D: GraphDriver + 'static> LlmClient for ContractMockLlm<D> {
    async fn extract_episode(
        &self,
        episode: &EpisodicNode,
        _existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        let mut entities = Vec::new();
        let mut edges = Vec::new();
        for line in episode.content.lines() {
            let parts: Vec<&str> = line.split('|').map(str::trim).collect();
            if parts.len() == 4 {
                let src = parts[0].to_string();
                let rel = parts[1].to_string();
                let dst = parts[2].to_string();
                let fact = parts[3].to_string();

                entities.push(ExtractedEntity {
                    name: src.clone(),
                    labels: vec!["Entity".to_string()],
                    summary: src.clone(),
                    attributes: serde_json::json!({}),
                });
                entities.push(ExtractedEntity {
                    name: dst.clone(),
                    labels: vec!["Entity".to_string()],
                    summary: dst.clone(),
                    attributes: serde_json::json!({}),
                });
                edges.push(ExtractedEdge {
                    source_name: src,
                    target_name: dst,
                    relation_name: rel,
                    fact,
                    valid_at: None,
                    invalid_at: None,
                    attributes: serde_json::json!({}),
                });
            }
        }
        Ok(ExtractionResult { entities, edges })
    }

    async fn detect_contradictions(
        &self,
        new_edge: &ExtractedEdge,
        _new_valid_at: DateTime<Utc>,
        _existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        let mut contradicted = Vec::new();
        for group_id in &self.groups {
            if let Some(src) = self
                .driver
                .find_entity_by_name(group_id, &new_edge.source_name)
                .await?
            {
                for edge in self.driver.get_entity_edges(group_id, src.uuid).await? {
                    if edge.source_node_uuid == src.uuid
                        && edge.name == new_edge.relation_name
                        && edge.fact != new_edge.fact
                    {
                        contradicted.push(edge.uuid);
                    }
                }
            }
        }
        Ok(ContradictionDecision {
            contradicted_edge_uuids: contradicted,
            reason: Some("contract test contradiction".to_string()),
        })
    }

    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(Some(deterministic_embedding(text, self.vector_dimensions)))
    }
}

/// Runs the full [`GraphDriver`] + [`TemporalEngine`] contract suite against `driver`:
/// - episode upsert (`save_episode`, `get_episode`, `list_episodes`)
/// - idempotent replay by episode UUID
/// - out-of-order episode ingestion and chronological timeline reconstruction
/// - entity & edge upsert with valid embeddings matching `vector_dimensions`
/// - bi-temporal contradiction/invalidation without hard delete
/// - `as_of` point-in-time search and RRF hybrid search
/// - bounded multi-hop neighbor expansion (`get_subgraph`) and entity history
/// - `group_id` tenant isolation
/// - preflight error handling for mismatched query vector dimensions
pub async fn run_driver_contract_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    driver.health_check().await.expect("driver health_check");

    let caps = driver.capabilities();
    let vector_dims = caps.max_embedding_dims.unwrap_or(4);

    let run_id = Uuid::new_v4();
    let group_a = format!("contract-a-{run_id}");
    let group_b = format!("contract-b-{run_id}");

    // 1. Direct episode upsert + retrieval
    let raw_ep_id = Uuid::new_v4();
    let now = Utc::now();
    let raw_ep = EpisodicNode {
        uuid: raw_ep_id,
        group_id: group_a.clone(),
        name: "direct-ep".to_string(),
        source: EpisodeSource::Text,
        source_description: "contract".to_string(),
        content: "raw".to_string(),
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
        entity_edges: Vec::new(),
    };
    driver.save_episode(&raw_ep).await.expect("save_episode");
    let fetched_ep = driver
        .get_episode(&group_a, raw_ep_id)
        .await
        .expect("get_episode")
        .expect("episode exists");
    assert_eq!(fetched_ep.uuid, raw_ep_id);
    assert!(
        !driver
            .list_episodes(&group_a, 10)
            .await
            .expect("list_episodes")
            .is_empty()
    );

    let llm = Arc::new(ContractMockLlm::new(
        driver.clone(),
        vec![group_a.clone(), group_b.clone()],
    ));
    let engine = TemporalEngine::new(driver.clone(), llm);

    // 2. Idempotent replay
    let ep1_id = Uuid::new_v4();
    let ep1_input = EpisodeInput {
        uuid: Some(ep1_id),
        tenant_id: Some("tenant-1".to_string()),
        group_id: group_a.clone(),
        name: "ep1".to_string(),
        source: EpisodeSource::Message,
        source_description: "hr".to_string(),
        content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
        reference_time: dt(2024, 1, 15),
    };
    let first = engine
        .ingest_episode(ep1_input.clone())
        .await
        .expect("first ingest");
    assert!(!first.deduplicated);
    assert_eq!(first.edges_created, 1);

    let replay = engine
        .ingest_episode(ep1_input)
        .await
        .expect("replay ingest");
    assert!(replay.deduplicated);

    // 3. Entity & edge upsert verification (including embedding dimensions)
    let alice = driver
        .find_entity_by_name(&group_a, "Alice")
        .await
        .expect("find Alice")
        .expect("Alice exists");
    assert_eq!(
        driver
            .get_entity(&group_a, alice.uuid)
            .await
            .expect("get_entity")
            .expect("Alice by uuid")
            .name,
        "Alice"
    );
    let initial_edges = driver
        .get_entity_edges(&group_a, alice.uuid)
        .await
        .expect("get_entity_edges");
    assert_eq!(initial_edges.len(), 1);
    assert_eq!(
        initial_edges[0].fact_embedding.as_ref().map(|v| v.len()),
        Some(vector_dims)
    );
    let acme_edge_uuid = initial_edges[0].uuid;

    // 4. Bi-temporal contradiction & invalidation without hard delete
    let ep2 = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("tenant-1".to_string()),
            group_id: group_a.clone(),
            name: "ep2".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | WORKS_AT | Globex | Alice works at Globex".to_string(),
            reference_time: dt(2024, 6, 1),
        })
        .await
        .expect("second ingest");
    assert_eq!(ep2.edges_created, 1);
    assert_eq!(ep2.edges_invalidated, 1);

    // Invalidated edge must still exist in storage (never hard-deleted)
    let invalidated_acme = driver
        .get_entity_edge(&group_a, acme_edge_uuid)
        .await
        .expect("get_entity_edge")
        .expect("invalidated edge preserved");
    assert_eq!(invalidated_acme.invalid_at, Some(dt(2024, 6, 1)));
    assert!(invalidated_acme.expired_at.is_some());

    // Entity history lookup includes both invalidated and active edges
    let alice_history = driver
        .get_entity_edges(&group_a, alice.uuid)
        .await
        .expect("get_entity_edges history");
    assert_eq!(alice_history.len(), 2);

    // 5. Out-of-order episode ingestion & chronological timeline reconstruction
    let ep_ooo = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("tenant-1".to_string()),
            group_id: group_a.clone(),
            name: "ep-ooo".to_string(),
            source: EpisodeSource::Message,
            source_description: "geo".to_string(),
            content: "Globex | LOCATED_IN | Seattle | Globex is located in Seattle".to_string(),
            reference_time: dt(2024, 3, 1),
        })
        .await
        .expect("out-of-order ingest");
    assert_eq!(ep_ooo.edges_created, 1);

    let timeline = driver
        .list_episodes(&group_a, 10)
        .await
        .expect("list_episodes timeline");
    let valid_times: Vec<DateTime<Utc>> = timeline.iter().map(|e| e.valid_at).collect();
    let mut sorted_desc = valid_times.clone();
    sorted_desc.sort_by(|a, b| b.cmp(a));
    assert_eq!(valid_times, sorted_desc);
    assert_eq!(timeline.len(), 4);

    // 6. Point-in-time (as_of) search & RRF hybrid search
    let current = engine
        .search(SearchQuery::new(&group_a, "Alice works"))
        .await
        .expect("current search");
    assert!(!current.is_empty());
    assert_eq!(current[0].edge.fact, "Alice works at Globex");
    assert!(current.iter().all(|r| r.edge.fact != "Alice works at Acme"));

    let mut q_march = SearchQuery::new(&group_a, "Alice works");
    q_march.as_of = Some(dt(2024, 3, 1));
    let march = engine.search(q_march).await.expect("march search");
    assert!(!march.is_empty());
    assert_eq!(march[0].edge.fact, "Alice works at Acme");
    assert!(march.iter().all(|r| r.edge.fact != "Alice works at Globex"));

    let mut q_before = SearchQuery::new(&group_a, "Alice works");
    q_before.as_of = Some(dt(2023, 12, 1));
    let before = engine.search(q_before).await.expect("before search");
    assert!(before.is_empty());

    // 7. Bounded multi-hop neighbor expansion (1-hop vs 2-hop)
    let subgraph_1 = engine
        .get_subgraph(&group_a, alice.uuid, 1, None)
        .await
        .expect("get_subgraph 1-hop");
    assert!(subgraph_1.nodes.iter().any(|n| n.name == "Alice"));
    assert!(subgraph_1.nodes.iter().any(|n| n.name == "Globex"));
    assert!(!subgraph_1.nodes.iter().any(|n| n.name == "Seattle"));
    assert_eq!(subgraph_1.edges.len(), 1);

    let subgraph_2 = engine
        .get_subgraph(&group_a, alice.uuid, 2, None)
        .await
        .expect("get_subgraph 2-hop");
    assert!(subgraph_2.nodes.iter().any(|n| n.name == "Seattle"));
    assert_eq!(subgraph_2.edges.len(), 2);

    // 8. group_id tenant isolation (writes/invalidations in group_a never leak into group_b)
    let ep_b = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("tenant-2".to_string()),
            group_id: group_b.clone(),
            name: "ep-b".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | WORKS_AT | Initech | Alice works at Initech".to_string(),
            reference_time: dt(2024, 2, 1),
        })
        .await
        .expect("group_b ingest");
    assert_eq!(ep_b.edges_created, 1);
    assert_eq!(ep_b.edges_invalidated, 0);

    let group_b_facts = engine
        .search(SearchQuery::new(&group_b, "Alice works"))
        .await
        .expect("search group_b");
    assert_eq!(group_b_facts.len(), 1);
    assert_eq!(group_b_facts[0].edge.fact, "Alice works at Initech");
    assert!(
        driver
            .find_entity_by_name(&group_b, "Globex")
            .await
            .expect("find Globex in group_b")
            .is_none()
    );

    // 9. Preflight error handling for mismatched query vector dimensions
    if caps.supports_vector_search
        && let Some(dims) = caps.max_embedding_dims
    {
        let err = driver
            .search_edges_vector(&group_a, &vec![1.0_f32; dims + 1], 5)
            .await
            .expect_err("mismatched vector dimensions must return CoreError::Driver");
        assert!(matches!(err, CoreError::Driver(_)));
    }
}

/// Runs concurrent Tokio tasks across multiple `group_id`s performing parallel episode upserts,
/// edge invalidations, and `as_of` / subgraph reads.
///
/// Asserts zero panics, no cross-tenant leakage, and consistent final state.
pub async fn run_concurrency_contract_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    let run_id = Uuid::new_v4();
    let num_groups = 4usize;
    let groups: Vec<String> = (0..num_groups)
        .map(|i| format!("concurrent-{i}-{run_id}"))
        .collect();

    // Seed one initial entity + edge per group so invalidation & read tasks have immediate targets.
    let mut seed_edges = Vec::with_capacity(num_groups);
    let mut seed_entities = Vec::with_capacity(num_groups);
    let now = Utc::now();

    for (idx, group_id) in groups.iter().enumerate() {
        let src = EntityNode {
            uuid: Uuid::new_v4(),
            group_id: group_id.clone(),
            name: format!("SeedSrc-{idx}"),
            labels: vec!["Entity".to_string()],
            summary: format!("Seed source {idx}"),
            attributes: serde_json::json!({}),
            name_embedding: None,
            valid_at: dt(2024, 1, 1),
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        let dst = EntityNode {
            uuid: Uuid::new_v4(),
            group_id: group_id.clone(),
            name: format!("SeedDst-{idx}"),
            labels: vec!["Entity".to_string()],
            summary: format!("Seed target {idx}"),
            attributes: serde_json::json!({}),
            name_embedding: None,
            valid_at: dt(2024, 1, 1),
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        driver.save_entity(&src).await.expect("save seed src");
        driver.save_entity(&dst).await.expect("save seed dst");

        let dims = driver.capabilities().max_embedding_dims.unwrap_or(4);
        let edge = EntityEdge {
            uuid: Uuid::new_v4(),
            group_id: group_id.clone(),
            source_node_uuid: src.uuid,
            target_node_uuid: dst.uuid,
            name: "SEED_REL".to_string(),
            fact: format!("SeedSrc-{idx} relates to SeedDst-{idx}"),
            fact_embedding: Some(deterministic_embedding("seed", dims)),
            episodes: Vec::new(),
            attributes: serde_json::json!({}),
            valid_at: dt(2024, 1, 1),
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        driver
            .save_entity_edge(&edge)
            .await
            .expect("save seed edge");
        seed_entities.push(src.uuid);
        seed_edges.push(edge.uuid);
    }

    let mut handles = Vec::new();
    for (idx, group_id) in groups.iter().enumerate() {
        let seed_entity_uuid = seed_entities[idx];
        let seed_edge_uuid = seed_edges[idx];

        // Writer tasks: concurrent episode upserts with distinct entities per task
        for w in 0..3usize {
            let drv = driver.clone();
            let gid = group_id.clone();
            let all_groups = groups.clone();
            handles.push(tokio::spawn(async move {
                let llm = Arc::new(ContractMockLlm::new(drv.clone(), all_groups));
                let engine = TemporalEngine::new(drv, llm);
                let ep_uuid = Uuid::new_v4();
                let res = engine
                    .ingest_episode(EpisodeInput {
                        uuid: Some(ep_uuid),
                        tenant_id: Some(format!("tenant-{idx}")),
                        group_id: gid.clone(),
                        name: format!("conc-ep-{idx}-{w}"),
                        source: EpisodeSource::Message,
                        source_description: "concurrency".to_string(),
                        content: format!(
                            "Worker{idx}_{w} | BELONGS_TO | Org{idx}_{w} | Worker{idx}_{w} belongs to Org{idx}_{w}"
                        ),
                        reference_time: dt(2024, 2, (w as u32) + 1),
                    })
                    .await
                    .expect("concurrent ingest_episode");
                assert!(!res.deduplicated);
                assert_eq!(res.edges_created, 1);
            }));
        }

        // Invalidation task
        {
            let drv = driver.clone();
            let gid = group_id.clone();
            handles.push(tokio::spawn(async move {
                drv.invalidate_edge(&gid, seed_edge_uuid, dt(2024, 6, 1), Utc::now())
                    .await
                    .expect("concurrent invalidate_edge");
            }));
        }

        // Reader tasks: as_of search + subgraph + entity_edges
        for _ in 0..2usize {
            let drv = driver.clone();
            let gid = group_id.clone();
            let all_groups = groups.clone();
            handles.push(tokio::spawn(async move {
                let llm = Arc::new(ContractMockLlm::new(drv.clone(), all_groups));
                let engine = TemporalEngine::new(drv.clone(), llm);
                let mut q = SearchQuery::new(&gid, "SeedSrc");
                q.as_of = Some(dt(2024, 3, 1));
                let _ = engine.search(q).await.expect("concurrent as_of search");
                let _ = drv
                    .get_subgraph(&gid, seed_entity_uuid, 1, Some(dt(2024, 3, 1)))
                    .await
                    .expect("concurrent get_subgraph");
                let _ = drv
                    .get_entity_edges(&gid, seed_entity_uuid)
                    .await
                    .expect("concurrent get_entity_edges");
            }));
        }
    }

    for handle in handles {
        handle.await.expect("concurrent task must not panic");
    }

    // Verify consistent final state and zero cross-tenant leakage
    for (idx, group_id) in groups.iter().enumerate() {
        let episodes = driver
            .list_episodes(group_id, 20)
            .await
            .expect("list_episodes after concurrency");
        assert_eq!(episodes.len(), 3, "expected 3 episodes in {group_id}");

        let invalidated = driver
            .get_entity_edge(group_id, seed_edges[idx])
            .await
            .expect("get invalidated seed edge")
            .expect("seed edge must be preserved");
        assert_eq!(invalidated.invalid_at, Some(dt(2024, 6, 1)));
        assert!(invalidated.expired_at.is_some());

        // Check another group's entity is not visible in this group
        let other_idx = (idx + 1) % num_groups;
        assert!(
            driver
                .find_entity_by_name(group_id, &format!("Worker{other_idx}_0"))
                .await
                .expect("cross-tenant lookup")
                .is_none(),
            "cross-tenant entity leaked into {group_id}"
        );
    }
}

/// Tests edge cases: empty-graph queries, missing entities, self-loops, multi-edges,
/// Unicode/special-character names & summaries, idempotent invalidation, and `max_hops` bounds.
pub async fn run_edge_case_contract_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    let run_id = Uuid::new_v4();
    let empty_group = format!("edge-empty-{run_id}");
    let group = format!("edge-cases-{run_id}");
    let now = Utc::now();

    // 1. Empty-graph queries
    assert!(
        driver
            .list_episodes(&empty_group, 10)
            .await
            .expect("empty list_episodes")
            .is_empty()
    );
    assert!(
        driver
            .find_entity_by_name(&empty_group, "Nobody")
            .await
            .expect("empty find_entity_by_name")
            .is_none()
    );
    assert!(
        driver
            .get_episode(&empty_group, Uuid::new_v4())
            .await
            .expect("empty get_episode")
            .is_none()
    );
    assert!(
        driver
            .get_entity(&empty_group, Uuid::new_v4())
            .await
            .expect("empty get_entity")
            .is_none()
    );
    assert!(
        driver
            .get_entity_edge(&empty_group, Uuid::new_v4())
            .await
            .expect("empty get_entity_edge")
            .is_none()
    );
    assert!(
        driver
            .search_edges_text(&empty_group, "anything", 10)
            .await
            .expect("empty search_edges_text")
            .is_empty()
    );

    // 2. Missing-entity history & subgraph lookups
    let missing_id = Uuid::new_v4();
    assert!(
        driver
            .get_entity_edges(&group, missing_id)
            .await
            .expect("missing entity edges")
            .is_empty()
    );
    let missing_sg = driver
        .get_subgraph(&group, missing_id, 2, None)
        .await
        .expect("missing entity subgraph");
    assert!(missing_sg.edges.is_empty());

    // 3. Unicode / special-character entity names & summaries
    let unicode_name = "東京本社 / Café \"Étoile\" — α & β 'test'";
    let unicode_summary = "日本語テスト: café naïve résumé 🚀 \"quotes\" & 'apostrophes'";
    let node_a = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        name: unicode_name.to_string(),
        labels: vec!["Org".to_string()],
        summary: unicode_summary.to_string(),
        attributes: serde_json::json!({ "note": unicode_summary }),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let node_b = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        name: "NodeB".to_string(),
        labels: vec!["Org".to_string()],
        summary: "Second node".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let node_c = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        name: "TwoHopAway".to_string(),
        labels: vec!["Org".to_string()],
        summary: "Third node".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver
        .save_entity(&node_a)
        .await
        .expect("save unicode node_a");
    driver.save_entity(&node_b).await.expect("save node_b");
    driver.save_entity(&node_c).await.expect("save node_c");

    let fetched_unicode = driver
        .find_entity_by_name(&group, unicode_name)
        .await
        .expect("find unicode entity")
        .expect("unicode entity exists");
    assert_eq!(fetched_unicode.uuid, node_a.uuid);
    assert_eq!(fetched_unicode.summary, unicode_summary);

    // 4. Self-loop and multi-edge updates between the same endpoints
    let self_loop = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        source_node_uuid: node_a.uuid,
        target_node_uuid: node_a.uuid,
        name: "OWNS_SUBSIDIARY".to_string(),
        fact: "Unicode org owns itself as holding".to_string(),
        fact_embedding: None,
        episodes: Vec::new(),
        attributes: serde_json::json!({}),
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let edge_ab_1 = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        source_node_uuid: node_a.uuid,
        target_node_uuid: node_b.uuid,
        name: "PARTNERS_WITH".to_string(),
        fact: "NodeA partners with NodeB".to_string(),
        fact_embedding: None,
        episodes: Vec::new(),
        attributes: serde_json::json!({}),
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let edge_ab_2 = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        source_node_uuid: node_a.uuid,
        target_node_uuid: node_b.uuid,
        name: "FUNDS".to_string(),
        fact: "NodeA funds NodeB".to_string(),
        fact_embedding: None,
        episodes: Vec::new(),
        attributes: serde_json::json!({}),
        valid_at: dt(2024, 1, 2),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let edge_bc = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        source_node_uuid: node_b.uuid,
        target_node_uuid: node_c.uuid,
        name: "SUPPLIES".to_string(),
        fact: "NodeB supplies TwoHopAway".to_string(),
        fact_embedding: None,
        episodes: Vec::new(),
        attributes: serde_json::json!({}),
        valid_at: dt(2024, 1, 3),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    for e in [&self_loop, &edge_ab_1, &edge_ab_2, &edge_bc] {
        driver.save_entity_edge(e).await.expect("save edge");
    }

    let between_all = driver
        .find_edges_between(&group, node_a.uuid, node_b.uuid, None)
        .await
        .expect("find_edges_between all");
    assert_eq!(between_all.len(), 2);

    let between_filtered = driver
        .find_edges_between(&group, node_a.uuid, node_b.uuid, Some("FUNDS"))
        .await
        .expect("find_edges_between filtered");
    assert_eq!(between_filtered.len(), 1);
    assert_eq!(between_filtered[0].uuid, edge_ab_2.uuid);

    let self_loops = driver
        .find_edges_between(&group, node_a.uuid, node_a.uuid, Some("OWNS_SUBSIDIARY"))
        .await
        .expect("find self-loop");
    assert_eq!(self_loops.len(), 1);

    // 5. Duplicate / repeated invalidation calls (idempotent invalidation)
    let inv_at = dt(2024, 5, 1);
    let exp_at = Utc::now();
    driver
        .invalidate_edge(&group, edge_ab_1.uuid, inv_at, exp_at)
        .await
        .expect("first invalidate_edge");
    driver
        .invalidate_edge(&group, edge_ab_1.uuid, inv_at, exp_at)
        .await
        .expect("repeated invalidate_edge must be idempotent");
    let preserved = driver
        .get_entity_edge(&group, edge_ab_1.uuid)
        .await
        .expect("get invalidated edge")
        .expect("edge still exists");
    assert_eq!(preserved.invalid_at, Some(inv_at));
    assert!(preserved.expired_at.is_some());

    // 6. max_hops = 0 and upper-bound clamping
    if driver.capabilities().supports_graph_traversal {
        let sg_zero = driver
            .get_subgraph(&group, node_a.uuid, 0, None)
            .await
            .expect("get_subgraph max_hops=0");
        assert!(
            !sg_zero.nodes.iter().any(|n| n.name == "TwoHopAway"),
            "max_hops=0 must never reach 2-hop neighbors"
        );

        let sg_clamped = driver
            .get_subgraph(&group, node_a.uuid, 100, None)
            .await
            .expect("get_subgraph max_hops=100");
        assert!(sg_clamped.nodes.iter().any(|n| n.name == "TwoHopAway"));
    }
}

/// Dynamically asserts that driver runtime behavior matches `driver.capabilities()`.
pub async fn run_capability_honesty_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    let caps = driver.capabilities();
    assert!(!caps.driver_name.is_empty());
    assert_eq!(caps.vector_index(), caps.supports_vector_search);
    assert_eq!(caps.fulltext_index(), caps.supports_fulltext_search);
    assert_eq!(
        caps.transactional_invalidations(),
        caps.supports_transactions
    );

    let group = format!("cap-honesty-{}", Uuid::new_v4());
    let now = Utc::now();
    let dims = caps.max_embedding_dims.unwrap_or(4);

    let src = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        name: "CapSrc".to_string(),
        labels: vec!["Entity".to_string()],
        summary: "Capability source".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let dst = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        name: "CapDst".to_string(),
        labels: vec!["Entity".to_string()],
        summary: "Capability target".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver.save_entity(&src).await.expect("save cap src");
    driver.save_entity(&dst).await.expect("save cap dst");

    let edge = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group.clone(),
        source_node_uuid: src.uuid,
        target_node_uuid: dst.uuid,
        name: "CAP_CHECK".to_string(),
        fact: "Capabilityhonesty uniquetokenfact".to_string(),
        fact_embedding: Some(deterministic_embedding("acme", dims)),
        episodes: Vec::new(),
        attributes: serde_json::json!({}),
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver.save_entity_edge(&edge).await.expect("save cap edge");

    // Fulltext search honesty
    let text_res = driver
        .search_edges_text(&group, "uniquetokenfact", 5)
        .await
        .expect("search_edges_text");
    if caps.supports_fulltext_search {
        assert!(
            text_res.iter().any(|e| e.uuid == edge.uuid),
            "supports_fulltext_search=true must return matching edge"
        );
    } else {
        assert!(
            text_res.is_empty(),
            "supports_fulltext_search=false must return empty results"
        );
    }

    // Vector search honesty
    let query_vec = deterministic_embedding("acme", dims);
    let vec_res = driver
        .search_edges_vector(&group, &query_vec, 5)
        .await
        .expect("search_edges_vector with valid dims");
    if caps.supports_vector_search {
        assert!(
            vec_res.iter().any(|(e, _)| e.uuid == edge.uuid),
            "supports_vector_search=true must return matching edge"
        );
        if let Some(max_dims) = caps.max_embedding_dims {
            let err = driver
                .search_edges_vector(&group, &vec![1.0_f32; max_dims + 1], 5)
                .await
                .expect_err("mismatched dims must fail with CoreError::Driver");
            assert!(matches!(err, CoreError::Driver(_)));
        }
    } else {
        assert!(
            vec_res.is_empty(),
            "supports_vector_search=false must return empty results"
        );
    }

    // Graph traversal honesty
    let sg = driver
        .get_subgraph(&group, src.uuid, 1, None)
        .await
        .expect("get_subgraph");
    if caps.supports_graph_traversal {
        assert!(sg.edges.iter().any(|e| e.uuid == edge.uuid));
    } else {
        assert!(sg.edges.is_empty());
        assert!(sg.nodes.is_empty());
    }
}

/// Verifies persistence across driver drop + reopen for persistent [`GraphDriver`] backends.
///
/// Writes episodes, entities, edges, and invalidations via `open_fn()`, drops the driver,
/// reopens via `open_fn()`, and asserts bi-temporal state (`valid_at`/`invalid_at`,
/// `created_at`/`expired_at`, `as_of` replay) survives restart.
pub async fn run_persistence_reopen_suite<D, F, Fut>(mut open_fn: F)
where
    D: GraphDriver + 'static,
    F: FnMut() -> Fut,
    Fut: Future<Output = Arc<D>>,
{
    let run_id = Uuid::new_v4();
    let group_id = format!("persist-{run_id}");
    let ep1_id = Uuid::new_v4();
    let ep2_id = Uuid::new_v4();
    let old_edge_uuid;

    {
        let driver = open_fn().await;
        let llm = Arc::new(ContractMockLlm::new(driver.clone(), vec![group_id.clone()]));
        let engine = TemporalEngine::new(driver.clone(), llm);

        engine
            .ingest_episode(EpisodeInput {
                uuid: Some(ep1_id),
                tenant_id: Some("persist-tenant".to_string()),
                group_id: group_id.clone(),
                name: "persist-ep1".to_string(),
                source: EpisodeSource::Message,
                source_description: "persist".to_string(),
                content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
                reference_time: dt(2024, 1, 15),
            })
            .await
            .expect("persist ep1");

        let alice = driver
            .find_entity_by_name(&group_id, "Alice")
            .await
            .expect("find Alice")
            .expect("Alice exists");
        old_edge_uuid = driver
            .get_entity_edges(&group_id, alice.uuid)
            .await
            .expect("get Alice edges")[0]
            .uuid;

        let ep2_res = engine
            .ingest_episode(EpisodeInput {
                uuid: Some(ep2_id),
                tenant_id: Some("persist-tenant".to_string()),
                group_id: group_id.clone(),
                name: "persist-ep2".to_string(),
                source: EpisodeSource::Message,
                source_description: "persist".to_string(),
                content: "Alice | WORKS_AT | Globex | Alice works at Globex".to_string(),
                reference_time: dt(2024, 6, 1),
            })
            .await
            .expect("persist ep2");
        assert_eq!(ep2_res.edges_invalidated, 1);

        drop(engine);
        drop(driver);
    }

    // Reopen against the same backing store
    let reopened = open_fn().await;
    reopened
        .health_check()
        .await
        .expect("reopened health_check");

    let ep1 = reopened
        .get_episode(&group_id, ep1_id)
        .await
        .expect("get ep1 after reopen")
        .expect("ep1 survived restart");
    assert_eq!(ep1.valid_at, dt(2024, 1, 15));

    let episodes = reopened
        .list_episodes(&group_id, 10)
        .await
        .expect("list_episodes after reopen");
    assert_eq!(episodes.len(), 2);

    let old_edge = reopened
        .get_entity_edge(&group_id, old_edge_uuid)
        .await
        .expect("get old_edge after reopen")
        .expect("invalidated edge survived restart");
    assert_eq!(old_edge.invalid_at, Some(dt(2024, 6, 1)));
    assert!(old_edge.expired_at.is_some());

    let llm2 = Arc::new(ContractMockLlm::new(
        reopened.clone(),
        vec![group_id.clone()],
    ));
    let engine2 = TemporalEngine::new(reopened.clone(), llm2);

    let current = engine2
        .search(SearchQuery::new(&group_id, "Alice works"))
        .await
        .expect("current search after reopen");
    assert!(!current.is_empty());
    assert_eq!(current[0].edge.fact, "Alice works at Globex");

    let mut q_march = SearchQuery::new(&group_id, "Alice works");
    q_march.as_of = Some(dt(2024, 3, 1));
    let march = engine2
        .search(q_march)
        .await
        .expect("as_of search after reopen");
    assert!(!march.is_empty());
    assert_eq!(march[0].edge.fact, "Alice works at Acme");
}

/// Comprehensive Graphiti-rebuilt feature parity suite across all [`GraphDriver`] backends:
/// - Episode ingestion, UUID idempotency, and `source` / `group_id` scoping
/// - Entity deduplication within a group vs. isolation across groups
/// - Contradiction invalidation + explicit `invalidate_edge` + idempotent repeat invalidation
/// - Out-of-order episode ingestion & `valid_at` DESC timeline reconstruction
/// - Bi-temporal `as_of` (valid-time) and `tx_as_of` (transaction-time) replay/auditing
/// - Hybrid RRF retrieval (text + vector + graph proximity, or Rust-side RRF fallback)
/// - Bounded `get_subgraph` (`max_hops = 0` and upper-bound clamping) & entity history
/// - Negative/regression checks (stale facts excluded, pre-epoch `as_of` empty, no cross-tenant bleed)
pub async fn run_graphiti_feature_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    driver.health_check().await.expect("driver health_check");
    let caps = driver.capabilities();
    let run_id = Uuid::new_v4();
    let group_a = format!("graphiti-a-{run_id}");
    let group_b = format!("graphiti-b-{run_id}");

    let llm = Arc::new(ContractMockLlm::new(
        driver.clone(),
        vec![group_a.clone(), group_b.clone()],
    ));
    let engine = TemporalEngine::new(driver.clone(), llm);

    let tx_before_all = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    // 1. Episode ingestion + UUID idempotency + source preservation
    let ep1_id = Uuid::new_v4();
    let ep1_input = EpisodeInput {
        uuid: Some(ep1_id),
        tenant_id: Some("graphiti-t1".to_string()),
        group_id: group_a.clone(),
        name: "graphiti-ep1".to_string(),
        source: EpisodeSource::Message,
        source_description: "chat".to_string(),
        content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
        reference_time: dt(2024, 1, 15),
    };
    let ep1_res = engine
        .ingest_episode(ep1_input.clone())
        .await
        .expect("ep1 ingest");
    assert!(!ep1_res.deduplicated);
    assert_eq!(ep1_res.edges_created, 1);

    let ep1_replay = engine.ingest_episode(ep1_input).await.expect("ep1 replay");
    assert!(ep1_replay.deduplicated);

    let stored_ep1 = driver
        .get_episode(&group_a, ep1_id)
        .await
        .expect("get_episode ep1")
        .expect("ep1 exists");
    assert_eq!(stored_ep1.source, EpisodeSource::Message);

    let alice_a = driver
        .find_entity_by_name(&group_a, "Alice")
        .await
        .expect("find Alice in group_a")
        .expect("Alice exists in group_a");
    let alice_a_edges = driver
        .get_entity_edges(&group_a, alice_a.uuid)
        .await
        .expect("get Alice edges");
    assert_eq!(
        alice_a_edges.len(),
        1,
        "replay must not create duplicate edges"
    );
    let acme_edge_uuid = alice_a_edges[0].uuid;

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let tx_between_ep1_ep2 = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    // 2. Contradiction invalidation + entity deduplication
    let ep2_res = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("graphiti-t1".to_string()),
            group_id: group_a.clone(),
            name: "graphiti-ep2".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | WORKS_AT | Globex | Alice works at Globex".to_string(),
            reference_time: dt(2024, 6, 1),
        })
        .await
        .expect("ep2 ingest");
    assert_eq!(ep2_res.edges_created, 1);
    assert_eq!(ep2_res.edges_invalidated, 1);

    // Entity deduplication: Alice UUID must be unchanged
    let alice_a_after = driver
        .find_entity_by_name(&group_a, "Alice")
        .await
        .expect("find Alice after ep2")
        .expect("Alice still exists");
    assert_eq!(alice_a.uuid, alice_a_after.uuid);

    // Old edge preserved (never hard-deleted) with invalid_at + expired_at
    let old_acme = driver
        .get_entity_edge(&group_a, acme_edge_uuid)
        .await
        .expect("get old acme edge")
        .expect("old acme edge preserved");
    assert_eq!(old_acme.invalid_at, Some(dt(2024, 6, 1)));
    assert!(old_acme.expired_at.is_some());

    // 3. Out-of-order episode ingestion & valid_at DESC timeline reconstruction
    let ep_ooo = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("graphiti-t1".to_string()),
            group_id: group_a.clone(),
            name: "graphiti-ep-ooo".to_string(),
            source: EpisodeSource::Text,
            source_description: "doc".to_string(),
            content: "Globex | LOCATED_IN | Seattle | Globex is located in Seattle".to_string(),
            reference_time: dt(2024, 3, 1),
        })
        .await
        .expect("out-of-order ingest");
    assert_eq!(ep_ooo.edges_created, 1);

    let timeline = driver
        .list_episodes(&group_a, 10)
        .await
        .expect("list_episodes");
    assert_eq!(timeline.len(), 3);
    let valid_times: Vec<DateTime<Utc>> = timeline.iter().map(|e| e.valid_at).collect();
    let mut expected_desc = valid_times.clone();
    expected_desc.sort_by(|a, b| b.cmp(a));
    assert_eq!(valid_times, expected_desc);

    // 4. Explicit invalidation + idempotency
    let ep_temp = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("graphiti-t1".to_string()),
            group_id: group_a.clone(),
            name: "graphiti-ep-temp".to_string(),
            source: EpisodeSource::Text,
            source_description: "temp".to_string(),
            content: "Alice | MENTORS | Bob | Alice mentors Bob".to_string(),
            reference_time: dt(2024, 4, 1),
        })
        .await
        .expect("ep_temp ingest");
    assert_eq!(ep_temp.edges_created, 1);
    let bob = driver
        .find_entity_by_name(&group_a, "Bob")
        .await
        .expect("find Bob")
        .expect("Bob exists");
    let mentor_edges = driver
        .find_edges_between(&group_a, alice_a.uuid, bob.uuid, Some("MENTORS"))
        .await
        .expect("find MENTORS edge");
    assert_eq!(mentor_edges.len(), 1);
    let mentor_edge_uuid = mentor_edges[0].uuid;

    engine
        .invalidate_edge(
            Some("graphiti-t1"),
            &group_a,
            mentor_edge_uuid,
            dt(2024, 7, 1),
        )
        .await
        .expect("explicit invalidate_edge");
    engine
        .invalidate_edge(
            Some("graphiti-t1"),
            &group_a,
            mentor_edge_uuid,
            dt(2024, 7, 1),
        )
        .await
        .expect("idempotent repeat invalidate_edge");
    let invalidated_mentor = driver
        .get_entity_edge(&group_a, mentor_edge_uuid)
        .await
        .expect("get invalidated mentor edge")
        .expect("mentor edge preserved");
    assert_eq!(invalidated_mentor.invalid_at, Some(dt(2024, 7, 1)));

    // 5. Point-in-time (as_of) & transaction-time (tx_as_of) auditing + negative regressions
    // Active search omits both superseded Acme and explicitly invalidated Bob edges
    let mut q_active = SearchQuery::new(&group_a, "Alice");
    q_active.center_node_uuid = Some(alice_a.uuid);
    let active_res = engine.search(q_active).await.expect("active search");
    assert!(
        active_res
            .iter()
            .any(|r| r.edge.fact == "Alice works at Globex")
    );
    assert!(
        active_res
            .iter()
            .all(|r| r.edge.fact != "Alice works at Acme" && r.edge.fact != "Alice mentors Bob"),
        "stale/invalidated edges must NOT appear in active search"
    );

    // Hybrid RRF rank metadata check (capabilities-aware)
    let globex_hit = active_res
        .iter()
        .find(|r| r.edge.fact == "Alice works at Globex")
        .expect("Globex hit");
    assert!(globex_hit.score > 0.0);
    if caps.supports_fulltext_search {
        assert!(globex_hit.rank_text.is_some());
    }
    if caps.supports_vector_search {
        assert!(globex_hit.rank_vector.is_some());
    } else {
        assert!(globex_hit.rank_vector.is_none());
    }
    if caps.supports_graph_traversal {
        assert!(globex_hit.rank_graph.is_some());
    }

    // include_invalid = true surfaces invalidated history
    let mut q_with_invalid = SearchQuery::new(&group_a, "Alice works");
    q_with_invalid.include_invalid = true;
    let with_invalid = engine
        .search(q_with_invalid)
        .await
        .expect("search with include_invalid");
    assert!(
        with_invalid
            .iter()
            .any(|r| r.edge.fact == "Alice works at Acme")
    );

    // as_of = Mar 1 returns Acme, omits Globex
    let mut q_mar = SearchQuery::new(&group_a, "Alice works");
    q_mar.as_of = Some(dt(2024, 3, 1));
    let mar_res = engine.search(q_mar).await.expect("as_of Mar 1 search");
    assert!(!mar_res.is_empty());
    assert_eq!(mar_res[0].edge.fact, "Alice works at Acme");
    assert!(
        mar_res
            .iter()
            .all(|r| r.edge.fact != "Alice works at Globex")
    );

    // as_of before episode valid_at returns empty
    let mut q_pre = SearchQuery::new(&group_a, "Alice works");
    q_pre.as_of = Some(dt(2023, 12, 1));
    assert!(
        engine
            .search(q_pre)
            .await
            .expect("as_of before valid_at")
            .is_empty()
    );

    // tx_as_of between ep1 and ep2: Acme was known (created_at <= tx < expired_at), Globex was not yet recorded
    let mut q_tx_mid = SearchQuery::new(&group_a, "Alice works");
    q_tx_mid.as_of = Some(dt(2024, 2, 1));
    q_tx_mid.tx_as_of = Some(tx_between_ep1_ep2);
    let tx_mid_res = engine.search(q_tx_mid).await.expect("tx_as_of mid search");
    assert_eq!(tx_mid_res.len(), 1);
    assert_eq!(tx_mid_res[0].edge.fact, "Alice works at Acme");

    // tx_as_of before ep1 was recorded: nothing was known yet
    let mut q_tx_pre = SearchQuery::new(&group_a, "Alice works");
    q_tx_pre.as_of = Some(dt(2024, 2, 1));
    q_tx_pre.tx_as_of = Some(tx_before_all);
    assert!(
        engine
            .search(q_tx_pre)
            .await
            .expect("tx_as_of before ep1")
            .is_empty()
    );

    // 6. Bounded subgraph expansion & entity history
    let alice_history = driver
        .get_entity_edges(&group_a, alice_a.uuid)
        .await
        .expect("alice history");
    assert_eq!(alice_history.len(), 3);

    if caps.supports_graph_traversal {
        let sg0 = engine
            .get_subgraph(&group_a, alice_a.uuid, 0, None)
            .await
            .expect("subgraph max_hops=0");
        assert!(!sg0.nodes.iter().any(|n| n.name == "Seattle"));

        let sg1 = engine
            .get_subgraph(&group_a, alice_a.uuid, 1, None)
            .await
            .expect("subgraph max_hops=1");
        assert!(sg1.nodes.iter().any(|n| n.name == "Globex"));
        assert!(!sg1.nodes.iter().any(|n| n.name == "Seattle"));

        let sg2 = engine
            .get_subgraph(&group_a, alice_a.uuid, 2, None)
            .await
            .expect("subgraph max_hops=2");
        assert!(sg2.nodes.iter().any(|n| n.name == "Seattle"));

        let sg_clamped = engine
            .get_subgraph(&group_a, alice_a.uuid, 100, None)
            .await
            .expect("subgraph max_hops=100");
        assert!(sg_clamped.nodes.iter().any(|n| n.name == "Seattle"));
    }

    // 7. group_id isolation & EpisodeSource::Json scoping
    let ep_b = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("graphiti-t2".to_string()),
            group_id: group_b.clone(),
            name: "graphiti-ep1".to_string(),
            source: EpisodeSource::Json,
            source_description: "webhook".to_string(),
            content: "Alice | WORKS_AT | Initech | Alice works at Initech".to_string(),
            reference_time: dt(2024, 2, 1),
        })
        .await
        .expect("group_b ingest");
    assert_eq!(ep_b.edges_created, 1);
    assert_eq!(ep_b.edges_invalidated, 0);

    let alice_b = driver
        .find_entity_by_name(&group_b, "Alice")
        .await
        .expect("find Alice in group_b")
        .expect("Alice in group_b");
    assert_ne!(alice_a.uuid, alice_b.uuid);
    assert!(
        driver
            .find_entity_by_name(&group_b, "Seattle")
            .await
            .expect("Seattle must not leak to group_b")
            .is_none()
    );

    // 8. Vector dimension preflight rejection
    if caps.supports_vector_search
        && let Some(dims) = caps.max_embedding_dims
    {
        let err = driver
            .search_edges_vector(&group_a, &vec![1.0_f32; dims + 1], 5)
            .await
            .expect_err("mismatched vector dims must fail with CoreError::Driver");
        assert!(matches!(err, CoreError::Driver(_)));
    }
}

/// Differential parity suite comparing normalized bi-temporal sets, `list_episodes`
/// tie-breaking, `group_id` isolation, and a `max_hops` sweep (`0, 1, 2, 8, 100`)
/// against a reference [`crate::InMemoryGraphDriver`].
pub async fn run_differential_parity_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    use std::collections::BTreeSet;

    let reference = Arc::new(crate::InMemoryGraphDriver::new());
    let run_id = Uuid::new_v4();
    let group_a = format!("diff-a-{run_id}");
    let group_b = format!("diff-b-{run_id}");
    let now = Utc::now();

    // 1. list_episodes tie-breaking parity (same valid_at, distinct UUIDs)
    let mut tie_uuids = [Uuid::new_v4(), Uuid::new_v4()];
    tie_uuids.sort();
    for (idx, ep_uuid) in tie_uuids.iter().enumerate() {
        let ep = EpisodicNode {
            uuid: *ep_uuid,
            group_id: group_a.clone(),
            name: format!("tie-{idx}"),
            source: EpisodeSource::Text,
            source_description: "diff".to_string(),
            content: "tie".to_string(),
            valid_at: dt(2024, 1, 1),
            invalid_at: None,
            created_at: now,
            expired_at: None,
            entity_edges: Vec::new(),
        };
        driver.save_episode(&ep).await.expect("driver save tie ep");
        reference.save_episode(&ep).await.expect("ref save tie ep");
    }
    let drv_eps: Vec<Uuid> = driver
        .list_episodes(&group_a, 10)
        .await
        .expect("driver list_episodes")
        .into_iter()
        .map(|e| e.uuid)
        .collect();
    let ref_eps: Vec<Uuid> = reference
        .list_episodes(&group_a, 10)
        .await
        .expect("ref list_episodes")
        .into_iter()
        .map(|e| e.uuid)
        .collect();
    assert_eq!(drv_eps, ref_eps);
    assert_eq!(drv_eps, tie_uuids.to_vec());

    // 2. Build a 9-hop chain N0 -> N1 -> ... -> N9 in group_a + isolated node in group_b
    let mut nodes = Vec::with_capacity(10);
    for i in 0..10 {
        let node = EntityNode {
            uuid: Uuid::new_v4(),
            group_id: group_a.clone(),
            name: format!("ChainNode-{i}"),
            labels: vec!["Chain".to_string()],
            summary: format!("Hop {i}"),
            attributes: serde_json::json!({}),
            name_embedding: None,
            valid_at: dt(2024, 1, 1),
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        driver
            .save_entity(&node)
            .await
            .expect("driver save chain node");
        reference
            .save_entity(&node)
            .await
            .expect("ref save chain node");
        nodes.push(node);
    }

    let isolated_b = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_b.clone(),
        name: "ChainNode-0".to_string(),
        labels: vec!["Chain".to_string()],
        summary: "Isolated B".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver
        .save_entity(&isolated_b)
        .await
        .expect("driver save isolated_b");
    reference
        .save_entity(&isolated_b)
        .await
        .expect("ref save isolated_b");

    let mut edges = Vec::with_capacity(9);
    for i in 0..9 {
        let edge = EntityEdge {
            uuid: Uuid::new_v4(),
            group_id: group_a.clone(),
            source_node_uuid: nodes[i].uuid,
            target_node_uuid: nodes[i + 1].uuid,
            name: "NEXT".to_string(),
            fact: format!("ChainNode-{i} connects to ChainNode-{}", i + 1),
            fact_embedding: None,
            episodes: Vec::new(),
            attributes: serde_json::json!({}),
            valid_at: dt(2024, 1, (i as u32) + 1),
            invalid_at: None,
            created_at: now,
            expired_at: None,
        };
        driver
            .save_entity_edge(&edge)
            .await
            .expect("driver save chain edge");
        reference
            .save_entity_edge(&edge)
            .await
            .expect("ref save chain edge");
        edges.push(edge);
    }

    // Invalidate edge 0->1 at 2024-05-01 and verify active vs include_invalid parity
    let inv_at = dt(2024, 5, 1);
    let exp_at = Utc::now();
    driver
        .invalidate_edge(&group_a, edges[0].uuid, inv_at, exp_at)
        .await
        .expect("driver invalidate edge 0");
    reference
        .invalidate_edge(&group_a, edges[0].uuid, inv_at, exp_at)
        .await
        .expect("ref invalidate edge 0");

    // Active edge set vs full history set from nodes[1]
    let drv_history: BTreeSet<Uuid> = driver
        .get_entity_edges(&group_a, nodes[1].uuid)
        .await
        .expect("driver history")
        .into_iter()
        .map(|e| e.uuid)
        .collect();
    let ref_history: BTreeSet<Uuid> = reference
        .get_entity_edges(&group_a, nodes[1].uuid)
        .await
        .expect("ref history")
        .into_iter()
        .map(|e| e.uuid)
        .collect();
    assert_eq!(drv_history, ref_history);
    assert_eq!(drv_history.len(), 2);

    // 3. max_hops sweep (0, 1, 2, 8, 100) from nodes[1] (active edges only: as_of = None)
    if driver.capabilities().supports_graph_traversal {
        for hops in [0usize, 1, 2, 8, 100] {
            let drv_sg = driver
                .get_subgraph(&group_a, nodes[1].uuid, hops, None)
                .await
                .expect("driver get_subgraph");
            let ref_sg = reference
                .get_subgraph(&group_a, nodes[1].uuid, hops, None)
                .await
                .expect("ref get_subgraph");

            let drv_nodes: BTreeSet<String> = drv_sg.nodes.into_iter().map(|n| n.name).collect();
            let ref_nodes: BTreeSet<String> = ref_sg.nodes.into_iter().map(|n| n.name).collect();
            assert_eq!(
                drv_nodes, ref_nodes,
                "subgraph node parity mismatch at max_hops={hops}"
            );

            let drv_edges: BTreeSet<Uuid> = drv_sg.edges.into_iter().map(|e| e.uuid).collect();
            let ref_edges: BTreeSet<Uuid> = ref_sg.edges.into_iter().map(|e| e.uuid).collect();
            assert_eq!(
                drv_edges, ref_edges,
                "subgraph edge parity mismatch at max_hops={hops}"
            );

            if hops == 0 {
                assert!(drv_edges.is_empty());
                assert_eq!(drv_nodes, BTreeSet::from(["ChainNode-1".to_string()]));
            }
        }

        // With as_of = 2024-03-01, edge 0->1 is still valid so ChainNode-0 is reachable from ChainNode-1
        let drv_past = driver
            .get_subgraph(&group_a, nodes[1].uuid, 1, Some(dt(2024, 3, 1)))
            .await
            .expect("driver past subgraph");
        let ref_past = reference
            .get_subgraph(&group_a, nodes[1].uuid, 1, Some(dt(2024, 3, 1)))
            .await
            .expect("ref past subgraph");
        let drv_past_nodes: BTreeSet<String> = drv_past.nodes.into_iter().map(|n| n.name).collect();
        let ref_past_nodes: BTreeSet<String> = ref_past.nodes.into_iter().map(|n| n.name).collect();
        assert_eq!(drv_past_nodes, ref_past_nodes);
        assert!(drv_past_nodes.contains("ChainNode-0"));
    }

    // group_b isolation
    assert!(
        driver
            .get_entity_edges(&group_b, isolated_b.uuid)
            .await
            .expect("group_b edges")
            .is_empty()
    );
}

/// Focused episodic & bi-temporal test suite covering:
/// - Explicit UUID replay idempotency (`deduplicated == true`, zero duplicate edges)
/// - `EpisodeSource` variant round-tripping (`Message`, `Json`, `Text`)
/// - Out-of-order ingestion, `valid_at DESC` timeline, and `uuid ASC` tie-breaking
/// - Half-open valid-time `as_of` boundaries (`[valid_at, invalid_at)`)
/// - Transaction-time `tx_as_of` audit (late-arriving backfill excluded before `tx_cutoff`)
/// - Contradiction superseding, `include_invalid: false/true` parity, idempotent `invalidate_edge`
/// - `group_id` isolation, Unicode/nested-JSON attributes, and `limit = 0` edge cases
pub async fn run_episodic_temporal_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    driver.health_check().await.expect("driver health_check");
    let run_id = Uuid::new_v4();
    let group_a = format!("ep-temp-a-{run_id}");
    let group_b = format!("ep-temp-b-{run_id}");

    let llm = Arc::new(ContractMockLlm::new(
        driver.clone(),
        vec![group_a.clone(), group_b.clone()],
    ));
    let engine = TemporalEngine::new(driver.clone(), llm);

    // 1. EpisodeSource round-tripping (Message, Json, Text) & UUID idempotent replay
    let ep_msg_id = Uuid::new_v4();
    let ep_msg_input = EpisodeInput {
        uuid: Some(ep_msg_id),
        tenant_id: Some("ep-t1".to_string()),
        group_id: group_a.clone(),
        name: "ep-message".to_string(),
        source: EpisodeSource::Message,
        source_description: "chat".to_string(),
        content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
        reference_time: dt(2024, 1, 15),
    };
    let first = engine
        .ingest_episode(ep_msg_input.clone())
        .await
        .expect("ingest Message");
    assert!(!first.deduplicated);
    assert_eq!(first.edges_created, 1);

    let replay = engine
        .ingest_episode(ep_msg_input)
        .await
        .expect("replay Message");
    assert!(replay.deduplicated);

    let alice = driver
        .find_entity_by_name(&group_a, "Alice")
        .await
        .expect("find Alice")
        .expect("Alice exists");
    let acme_edges = driver
        .get_entity_edges(&group_a, alice.uuid)
        .await
        .expect("Alice edges");
    assert_eq!(acme_edges.len(), 1);
    let acme_edge_uuid = acme_edges[0].uuid;

    let ep_json_id = Uuid::new_v4();
    engine
        .ingest_episode(EpisodeInput {
            uuid: Some(ep_json_id),
            tenant_id: Some("ep-t1".to_string()),
            group_id: group_a.clone(),
            name: "ep-json".to_string(),
            source: EpisodeSource::Json,
            source_description: "webhook".to_string(),
            content: "Acme | BASED_IN | Austin | Acme is based in Austin".to_string(),
            reference_time: dt(2024, 2, 1),
        })
        .await
        .expect("ingest Json");

    let ep_text_id = Uuid::new_v4();
    engine
        .ingest_episode(EpisodeInput {
            uuid: Some(ep_text_id),
            tenant_id: Some("ep-t1".to_string()),
            group_id: group_a.clone(),
            name: "ep-text".to_string(),
            source: EpisodeSource::Text,
            source_description: "doc".to_string(),
            content: "Bob | ADVISES | Acme | Bob advises Acme".to_string(),
            reference_time: dt(2024, 3, 1),
        })
        .await
        .expect("ingest Text");

    assert_eq!(
        driver
            .get_episode(&group_a, ep_msg_id)
            .await
            .expect("get msg")
            .expect("msg exists")
            .source,
        EpisodeSource::Message
    );
    assert_eq!(
        driver
            .get_episode(&group_a, ep_json_id)
            .await
            .expect("get json")
            .expect("json exists")
            .source,
        EpisodeSource::Json
    );
    assert_eq!(
        driver
            .get_episode(&group_a, ep_text_id)
            .await
            .expect("get text")
            .expect("text exists")
            .source,
        EpisodeSource::Text
    );

    // Capture transaction-time cutoff BEFORE late-arriving backfill
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    let tx_cutoff = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;

    // 2. Late-arriving backfill with older valid_at (2024-01-05)
    let ep_backfill_id = Uuid::new_v4();
    engine
        .ingest_episode(EpisodeInput {
            uuid: Some(ep_backfill_id),
            tenant_id: Some("ep-t1".to_string()),
            group_id: group_a.clone(),
            name: "ep-backfill".to_string(),
            source: EpisodeSource::Text,
            source_description: "backfill".to_string(),
            content: "Carol | FOUNDED | Acme | Carol founded Acme".to_string(),
            reference_time: dt(2024, 1, 5),
        })
        .await
        .expect("ingest backfill");

    // tx_as_of = tx_cutoff excludes the late backfill even though its valid_at <= 2024-01-10
    let mut q_tx_before_backfill = SearchQuery::new(&group_a, "Carol founded");
    q_tx_before_backfill.as_of = Some(dt(2024, 1, 10));
    q_tx_before_backfill.tx_as_of = Some(tx_cutoff);
    let pre_backfill = engine
        .search(q_tx_before_backfill)
        .await
        .expect("tx_as_of before backfill");
    assert!(
        pre_backfill
            .iter()
            .all(|r| r.edge.fact != "Carol founded Acme"),
        "late backfill must be invisible before tx_cutoff"
    );

    // Without tx_as_of, backfill is visible at as_of = 2024-01-10
    let mut q_after_backfill = SearchQuery::new(&group_a, "Carol founded");
    q_after_backfill.as_of = Some(dt(2024, 1, 10));
    let post_backfill = engine
        .search(q_after_backfill)
        .await
        .expect("as_of without tx_cutoff");
    assert!(
        post_backfill
            .iter()
            .any(|r| r.edge.fact == "Carol founded Acme")
    );

    // 3. Deterministic tie-breaking on equal valid_at (2024-04-01)
    let mut tie_ids = [Uuid::new_v4(), Uuid::new_v4()];
    tie_ids.sort();
    for (idx, id) in tie_ids.iter().enumerate() {
        driver
            .save_episode(&EpisodicNode {
                uuid: *id,
                group_id: group_a.clone(),
                name: format!("tie-ep-{idx}"),
                source: EpisodeSource::Text,
                source_description: "tie".to_string(),
                content: "tie".to_string(),
                valid_at: dt(2024, 4, 1),
                invalid_at: None,
                created_at: Utc::now(),
                expired_at: None,
                entity_edges: Vec::new(),
            })
            .await
            .expect("save tie episode");
    }

    let timeline = driver
        .list_episodes(&group_a, 20)
        .await
        .expect("list_episodes timeline");
    assert_eq!(timeline.len(), 6);
    assert_eq!(timeline[0].uuid, tie_ids[0]);
    assert_eq!(timeline[1].uuid, tie_ids[1]);
    assert_eq!(timeline[2].uuid, ep_text_id);
    assert_eq!(timeline[3].uuid, ep_json_id);
    assert_eq!(timeline[4].uuid, ep_msg_id);
    assert_eq!(timeline[5].uuid, ep_backfill_id);

    // 4. Contradiction superseding & half-open [valid_at, invalid_at) boundaries
    let inv_res = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("ep-t1".to_string()),
            group_id: group_a.clone(),
            name: "ep-contradiction".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | WORKS_AT | Globex | Alice works at Globex".to_string(),
            reference_time: dt(2024, 6, 1),
        })
        .await
        .expect("ingest contradiction");
    assert_eq!(inv_res.edges_invalidated, 1);

    // Idempotent repeated invalidate_edge on already-invalidated edge
    driver
        .invalidate_edge(&group_a, acme_edge_uuid, dt(2024, 6, 1), Utc::now())
        .await
        .expect("idempotent repeat invalidate_edge");

    let preserved_acme = driver
        .get_entity_edge(&group_a, acme_edge_uuid)
        .await
        .expect("get acme edge")
        .expect("acme edge preserved");
    assert_eq!(preserved_acme.invalid_at, Some(dt(2024, 6, 1)));
    assert!(preserved_acme.expired_at.is_some());

    // Exact valid_at inclusion: as_of = 2024-01-15 includes Acme
    let mut q_exact_start = SearchQuery::new(&group_a, "Alice works");
    q_exact_start.as_of = Some(dt(2024, 1, 15));
    let exact_start = engine
        .search(q_exact_start)
        .await
        .expect("as_of exact valid_at");
    assert!(
        exact_start
            .iter()
            .any(|r| r.edge.fact == "Alice works at Acme")
    );

    // Half-open invalid_at exclusion: as_of = 2024-06-01 excludes Acme, includes Globex
    let mut q_exact_inv = SearchQuery::new(&group_a, "Alice works");
    q_exact_inv.as_of = Some(dt(2024, 6, 1));
    let exact_inv = engine
        .search(q_exact_inv)
        .await
        .expect("as_of exact invalid_at");
    assert!(
        exact_inv
            .iter()
            .any(|r| r.edge.fact == "Alice works at Globex")
    );
    assert!(
        exact_inv
            .iter()
            .all(|r| r.edge.fact != "Alice works at Acme")
    );

    // include_invalid: false vs true parity
    let active_only = engine
        .search(SearchQuery::new(&group_a, "Alice works"))
        .await
        .expect("active search");
    assert!(
        active_only
            .iter()
            .all(|r| r.edge.fact != "Alice works at Acme")
    );

    let mut q_incl = SearchQuery::new(&group_a, "Alice works");
    q_incl.include_invalid = true;
    let with_inv = engine.search(q_incl).await.expect("include_invalid search");
    assert!(
        with_inv
            .iter()
            .any(|r| r.edge.fact == "Alice works at Acme")
    );

    // 5. Unicode & nested-JSON attributes + limit = 0 + group_id isolation
    let now = Utc::now();
    let unicode_entity = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_b.clone(),
        name: "東京支社 / \"Étoile\"".to_string(),
        labels: vec!["Org".to_string()],
        summary: "Nested JSON & Unicode".to_string(),
        attributes: serde_json::json!({
            "nested": { "tags": ["α", "β"], "count": 42 },
            "unicode": "日本語"
        }),
        name_embedding: None,
        valid_at: dt(2024, 1, 1),
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver
        .save_entity(&unicode_entity)
        .await
        .expect("save unicode entity");
    let fetched_u = driver
        .get_entity(&group_b, unicode_entity.uuid)
        .await
        .expect("get unicode entity")
        .expect("unicode entity exists");
    assert_eq!(fetched_u.attributes["nested"]["count"], 42);
    assert_eq!(fetched_u.attributes["unicode"], "日本語");

    // group_id isolation: group_b cannot see group_a's Alice
    assert!(
        driver
            .find_entity_by_name(&group_b, "Alice")
            .await
            .expect("find Alice in group_b")
            .is_none()
    );

    // limit = 0 edge cases
    let mut q_zero = SearchQuery::new(&group_a, "Alice");
    q_zero.limit = 0;
    assert!(
        engine
            .search(q_zero)
            .await
            .expect("search limit=0")
            .is_empty()
    );
    assert!(
        driver
            .list_episodes(&group_a, 0)
            .await
            .expect("list_episodes limit=0")
            .is_empty()
    );
}

/// Comprehensive Graphiti Core 1.0 / MCP 2.0 parity suite covering:
/// - `OntologySchema` parent-type hierarchies (`Employee` -> `Person`, `MANAGES` -> `RELATES_TO`)
/// - Nested attribute round-tripping
/// - Episode provenance (`get_episode_provenance`)
/// - Update-by-`(uuid, group_id)` with embedding regeneration (`update_entity`, `update_entity_edge`, `update_episode`)
/// - Idempotent single-episode delete, edge-type delete, and `group_id` purge without cross-tenant leakage
/// - `search_nodes`, `search_episodes`, and `search_edges` parity
/// - Explicit `build_communities` with bounded sweep cap and `group_id` isolation
/// - Concurrency pacing (`EngineConfig` semaphores) under parallel `group_id` writes
pub async fn run_core10_parity_suite<D: GraphDriver + 'static>(driver: Arc<D>) {
    use crate::{EdgeTypeSpec, EngineConfig, EntityTypeSpec, OntologySchema};

    driver.health_check().await.expect("health_check");
    let run_id = Uuid::new_v4();
    let group_a = format!("core10-a-{run_id}");
    let group_b = format!("core10-b-{run_id}");

    let ontology = OntologySchema {
        entity_types: vec![
            EntityTypeSpec {
                name: "Person".to_string(),
                parent_type: None,
                description: "Human".to_string(),
                required_attributes: vec![],
            },
            EntityTypeSpec {
                name: "Employee".to_string(),
                parent_type: Some("Person".to_string()),
                description: "Company employee".to_string(),
                required_attributes: vec![],
            },
        ],
        edge_types: vec![
            EdgeTypeSpec {
                name: "RELATES_TO".to_string(),
                parent_type: None,
                description: "Base relation".to_string(),
                source_types: vec![],
                target_types: vec![],
            },
            EdgeTypeSpec {
                name: "MANAGES".to_string(),
                parent_type: Some("RELATES_TO".to_string()),
                description: "Management relation".to_string(),
                source_types: vec!["Employee".to_string()],
                target_types: vec!["Employee".to_string()],
            },
        ],
    };

    let llm = Arc::new(ContractMockLlm::new(
        driver.clone(),
        vec![group_a.clone(), group_b.clone()],
    ));
    let engine = TemporalEngine::with_config(
        driver.clone(),
        llm,
        EngineConfig {
            max_concurrent_extractions: 2,
            max_concurrent_embeddings: 2,
            community_max_sweeps: 3,
        },
        Some(ontology),
    );

    // 1. Ingest episodes in group_a and group_b
    let ep_a = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("t1".to_string()),
            group_id: group_a.clone(),
            name: "org-setup".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | MANAGES | Bob | Alice manages Bob".to_string(),
            reference_time: dt(2024, 1, 10),
        })
        .await
        .expect("ingest group_a");

    let ep_b = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("t2".to_string()),
            group_id: group_b.clone(),
            name: "org-b".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | MANAGES | Carol | Alice manages Carol".to_string(),
            reference_time: dt(2024, 1, 12),
        })
        .await
        .expect("ingest group_b");
    assert_eq!(ep_b.edges_created, 1);

    // 2. Provenance lineage
    let (prov_ep, prov_edges) = engine
        .get_episode_provenance(&group_a, ep_a.episode_uuid)
        .await
        .expect("get_episode_provenance");
    assert_eq!(prov_ep.expect("episode exists").uuid, ep_a.episode_uuid);
    assert_eq!(prov_edges.len(), 1);
    let edge_uuid = prov_edges[0].uuid;

    // 3. Update entity with subtype label + nested attributes -> embedding regenerated
    let alice = driver
        .find_entity_by_name(&group_a, "Alice")
        .await
        .expect("find Alice")
        .expect("Alice exists");
    let updated_alice = engine
        .update_entity(
            &group_a,
            alice.uuid,
            Some("Alice Updated".to_string()),
            Some(vec!["Employee".to_string()]),
            Some("Staff manager".to_string()),
            Some(serde_json::json!({"nested": {"dept": "eng", "tags": ["lead", "rust"]}})),
        )
        .await
        .expect("update_entity");
    assert_eq!(updated_alice.name, "Alice Updated");
    assert!(updated_alice.name_embedding.is_some());
    assert_eq!(updated_alice.attributes["nested"]["dept"], "eng");

    // 4. Ontology parent-type filtering: search_nodes("Person") matches "Employee"
    let node_hits = engine
        .search_nodes(&group_a, "Alice", &["Person".to_string()], 10)
        .await
        .expect("search_nodes");
    assert_eq!(node_hits.len(), 1);
    assert_eq!(node_hits[0].entity.uuid, alice.uuid);

    // search_edges("RELATES_TO") matches "MANAGES"
    let mut edge_q = SearchQuery::new(&group_a, "manages");
    edge_q.edge_names = vec!["RELATES_TO".to_string()];
    let edge_hits = engine.search_edges(edge_q).await.expect("search_edges");
    assert_eq!(edge_hits.len(), 1);

    // search_episodes
    let ep_hits = engine
        .search_episodes(&group_a, "org-setup", 10)
        .await
        .expect("search_episodes");
    assert_eq!(ep_hits.len(), 1);

    // 5. Update episode & edge fact -> fact_embedding regenerated
    let upd_ep = engine
        .update_episode(
            &group_a,
            ep_a.episode_uuid,
            Some("org-setup-v2".to_string()),
            None,
            None,
        )
        .await
        .expect("update_episode");
    assert_eq!(upd_ep.name, "org-setup-v2");

    let upd_edge = engine
        .update_entity_edge(
            &group_a,
            edge_uuid,
            None,
            Some("Alice Updated manages Bob at Acme".to_string()),
            None,
        )
        .await
        .expect("update_entity_edge");
    assert_eq!(upd_edge.fact, "Alice Updated manages Bob at Acme");
    assert!(upd_edge.fact_embedding.is_some());

    // 6. Explicit build_communities & group_id isolation
    let comm_res = engine
        .build_communities(std::slice::from_ref(&group_a))
        .await
        .expect("build_communities");
    assert!(comm_res.communities_created >= 1);
    assert!(comm_res.sweeps <= 3);
    assert!(
        !engine
            .list_communities(&group_a, 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        engine
            .list_communities(&group_b, 10)
            .await
            .unwrap()
            .is_empty()
    );

    // 6b. Batch episode ingest & normalized exact-match entity deduplication
    let batch_ep_id = Uuid::new_v4();
    let batch_res = engine
        .ingest_episodes_batch(vec![
            EpisodeInput {
                uuid: Some(batch_ep_id),
                tenant_id: Some("t1".to_string()),
                group_id: group_a.clone(),
                name: "batch-1".to_string(),
                source: EpisodeSource::Text,
                source_description: "batch".to_string(),
                content: "  alice   updated  | MENTORS | Bob | Alice mentors Bob".to_string(),
                reference_time: dt(2024, 1, 15),
            },
            EpisodeInput {
                uuid: Some(batch_ep_id),
                tenant_id: Some("t1".to_string()),
                group_id: group_a.clone(),
                name: "batch-1-replay".to_string(),
                source: EpisodeSource::Text,
                source_description: "batch".to_string(),
                content: "  alice   updated  | MENTORS | Bob | Alice mentors Bob".to_string(),
                reference_time: dt(2024, 1, 15),
            },
        ])
        .await
        .expect("ingest_episodes_batch");
    assert_eq!(batch_res.len(), 2);
    assert!(!batch_res[0].deduplicated);
    assert!(batch_res[1].deduplicated);
    // Still only 2 entities in group_a ("Alice Updated", "Bob")
    assert_eq!(driver.list_entities(&group_a, 10).await.unwrap().len(), 2);

    // 7. Deletes in group_a never touch group_b, and repeat delete_episode is idempotent
    assert!(
        engine
            .delete_episode(&group_a, ep_a.episode_uuid)
            .await
            .unwrap()
    );
    assert!(
        !engine
            .delete_episode(&group_a, ep_a.episode_uuid)
            .await
            .unwrap()
    );
    assert_eq!(
        engine
            .delete_entity_edges_by_type(&group_a, "MANAGES")
            .await
            .expect("delete_entity_edges_by_type"),
        1
    );
    engine.delete_group(&group_a).await.expect("delete_group");
    assert!(driver.list_entities(&group_a, 10).await.unwrap().is_empty());

    // group_b untouched
    assert!(
        driver
            .find_entity_by_name(&group_b, "Carol")
            .await
            .unwrap()
            .is_some()
    );

    // 8. Concurrency pacing under parallel group_id writes (no deadlock)
    let engine = Arc::new(engine);
    let mut handles = Vec::new();
    for i in 0..4usize {
        let eng = engine.clone();
        let gid = format!("core10-conc-{i}-{run_id}");
        handles.push(tokio::spawn(async move {
            let res = eng
                .ingest_episode(EpisodeInput {
                    uuid: None,
                    tenant_id: None,
                    group_id: gid,
                    name: format!("c-{i}"),
                    source: EpisodeSource::Text,
                    source_description: "conc".to_string(),
                    content: format!("U{i} | KNOWS | V{i} | U{i} knows V{i}"),
                    reference_time: dt(2024, 2, 1),
                })
                .await
                .expect("paced concurrent ingest");
            assert_eq!(res.edges_created, 1);
        }));
    }
    for h in handles {
        h.await.expect("paced task must not panic");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::InMemoryGraphDriver;

    #[tokio::test]
    async fn in_memory_driver_passes_shared_contract_suite() {
        let driver = Arc::new(InMemoryGraphDriver::new());
        run_driver_contract_suite(driver.clone()).await;
        run_concurrency_contract_suite(driver.clone()).await;
        run_edge_case_contract_suite(driver.clone()).await;
        run_capability_honesty_suite(driver.clone()).await;
        run_graphiti_feature_suite(driver.clone()).await;
        run_differential_parity_suite(driver.clone()).await;
        run_core10_parity_suite(driver).await;
    }
}
