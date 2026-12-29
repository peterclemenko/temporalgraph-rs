use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, TimeZone, Utc};
use schemars::schema_for;
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodeInput, EpisodeSource,
    EpisodicEdge, EpisodicNode, ExtractedEdge, ExtractedEntity, ExtractionResult, GraphDriver,
    InMemoryGraphDriver, LlmClient, ScoredFact, SearchQuery, Subgraph, TemporalEngine,
};
use uuid::Uuid;

fn dt(year: i32, month: u32, day: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(year, month, day, 0, 0, 0).unwrap()
}

/// Deterministic mock LLM that parses simple `"<Subject>|<RELATION>|<Object>|<fact>"` lines
/// from `episode.content` and flags existing edges with the same `relation_name` as contradictions.
struct DeterministicLlm;

fn deterministic_embedding(text: &str) -> Vec<f32> {
    let lower = text.to_lowercase();
    let v0 = if lower.contains("acme") { 1.0 } else { 0.0 };
    let v1 = if lower.contains("globex") { 1.0 } else { 0.0 };
    let v2 = if lower.contains("alice") { 0.5 } else { 0.0 };
    let v3 = if lower.contains("paris") || lower.contains("berlin") || lower.contains("tokyo") {
        1.0
    } else {
        0.0
    };
    vec![v0, v1, v2, v3]
}

#[async_trait]
impl LlmClient for DeterministicLlm {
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
        existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        let contradicted = existing_edges
            .iter()
            .filter(|e| e.name == new_edge.relation_name && e.fact != new_edge.fact)
            .map(|e| e.uuid)
            .collect();
        Ok(ContradictionDecision {
            contradicted_edge_uuids: contradicted,
            reason: Some("same relation between same entities with differing fact".to_string()),
        })
    }

    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(Some(deterministic_embedding(text)))
    }
}

/// Mock LLM that flags any existing edge with the same `relation_name` from the same source
/// as a contradiction—even across different target entities (e.g., `WORKS_AT` Acme vs Globex).
struct RelationScopedContradictionLlm {
    driver: Arc<InMemoryGraphDriver>,
}

#[async_trait]
impl LlmClient for RelationScopedContradictionLlm {
    async fn extract_episode(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        DeterministicLlm
            .extract_episode(episode, existing_entities)
            .await
    }

    async fn detect_contradictions(
        &self,
        new_edge: &ExtractedEdge,
        _new_valid_at: DateTime<Utc>,
        _existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        // Look up all edges incident to source entity in the driver's group.
        // In this test, we check all groups via known group ids or just find by name.
        let mut contradicted = Vec::new();
        for group_id in ["g1", "g2", "ooo", "ooo3"] {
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
            reason: Some("single-valued relation".to_string()),
        })
    }

    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(Some(deterministic_embedding(text)))
    }
}

#[tokio::test]
async fn idempotency_tracks_episode_uuid() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(DeterministicLlm);
    let engine = TemporalEngine::new(driver.clone(), llm);

    let ep_id = Uuid::new_v4();
    let input = EpisodeInput {
        uuid: Some(ep_id),
        tenant_id: Some("tenant-a".to_string()),
        group_id: "g1".to_string(),
        name: "ep1".to_string(),
        source: EpisodeSource::Text,
        source_description: "test".to_string(),
        content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
        reference_time: dt(2024, 1, 15),
    };

    let first = engine.ingest_episode(input.clone()).await.unwrap();
    assert!(!first.deduplicated);
    assert_eq!(first.edges_created, 1);

    let second = engine.ingest_episode(input).await.unwrap();
    assert!(second.deduplicated);
    assert_eq!(driver.total_entity_edges("g1"), 1);
}

#[tokio::test]
async fn contradiction_invalidates_without_hard_delete_and_supports_point_in_time_replay() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(RelationScopedContradictionLlm {
        driver: driver.clone(),
    });
    let engine = TemporalEngine::new(driver.clone(), llm);

    let res1 = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "g1".to_string(),
            name: "jan".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
            reference_time: dt(2024, 1, 1),
        })
        .await
        .unwrap();
    assert_eq!(res1.edges_created, 1);
    assert_eq!(res1.edges_invalidated, 0);

    let res2 = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "g1".to_string(),
            name: "jun".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | WORKS_AT | Globex | Alice works at Globex".to_string(),
            reference_time: dt(2024, 6, 1),
        })
        .await
        .unwrap();
    assert_eq!(res2.edges_created, 1);
    assert_eq!(res2.edges_invalidated, 1);

    // No hard deletes: both edges remain in storage.
    assert_eq!(driver.total_entity_edges("g1"), 2);

    // Current state (as_of = None) returns only Globex.
    let current = engine
        .search(SearchQuery::new("g1", "Alice works"))
        .await
        .unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].edge.fact, "Alice works at Globex");
    assert!(current[0].rank_text.is_some());
    assert!(current[0].rank_vector.is_some());

    // Point-in-time replay at 2024-03-01 returns Acme.
    let mut q_march = SearchQuery::new("g1", "Alice works");
    q_march.as_of = Some(dt(2024, 3, 1));
    let march = engine.search(q_march).await.unwrap();
    assert_eq!(march.len(), 1);
    assert_eq!(march[0].edge.fact, "Alice works at Acme");

    // Point-in-time replay at 2024-07-01 returns Globex.
    let mut q_july = SearchQuery::new("g1", "Alice works");
    q_july.as_of = Some(dt(2024, 7, 1));
    let july = engine.search(q_july).await.unwrap();
    assert_eq!(july.len(), 1);
    assert_eq!(july[0].edge.fact, "Alice works at Globex");

    // Point-in-time replay before 2024-01-01 returns nothing.
    let mut q_before = SearchQuery::new("g1", "Alice works");
    q_before.as_of = Some(dt(2023, 12, 1));
    let before = engine.search(q_before).await.unwrap();
    assert!(before.is_empty());
}

#[tokio::test]
async fn out_of_order_episodes_reconstruct_accurate_timeline() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(RelationScopedContradictionLlm {
        driver: driver.clone(),
    });
    let engine = TemporalEngine::new(driver.clone(), llm);

    // Ingest t3 (2024-09-01) first, then t1 (2024-01-01), then t2 (2024-05-01).
    engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "ooo3".to_string(),
            name: "sep".to_string(),
            source: EpisodeSource::Text,
            source_description: "log".to_string(),
            content: "Alice | LIVES_IN | Tokyo | Alice lives in Tokyo".to_string(),
            reference_time: dt(2024, 9, 1),
        })
        .await
        .unwrap();

    engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "ooo3".to_string(),
            name: "jan".to_string(),
            source: EpisodeSource::Text,
            source_description: "log".to_string(),
            content: "Alice | LIVES_IN | Paris | Alice lives in Paris".to_string(),
            reference_time: dt(2024, 1, 1),
        })
        .await
        .unwrap();

    engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "ooo3".to_string(),
            name: "may".to_string(),
            source: EpisodeSource::Text,
            source_description: "log".to_string(),
            content: "Alice | LIVES_IN | Berlin | Alice lives in Berlin".to_string(),
            reference_time: dt(2024, 5, 1),
        })
        .await
        .unwrap();

    assert_eq!(driver.total_entity_edges("ooo3"), 3);

    // Current state -> Tokyo
    let current = engine
        .search(SearchQuery::new("ooo3", "Alice lives"))
        .await
        .unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].edge.fact, "Alice lives in Tokyo");

    // 2024-03-01 -> Paris
    let mut q_mar = SearchQuery::new("ooo3", "Alice lives");
    q_mar.as_of = Some(dt(2024, 3, 1));
    let mar = engine.search(q_mar).await.unwrap();
    assert_eq!(mar.len(), 1);
    assert_eq!(mar[0].edge.fact, "Alice lives in Paris");

    // 2024-06-01 -> Berlin
    let mut q_jun = SearchQuery::new("ooo3", "Alice lives");
    q_jun.as_of = Some(dt(2024, 6, 1));
    let jun = engine.search(q_jun).await.unwrap();
    assert_eq!(jun.len(), 1);
    assert_eq!(jun[0].edge.fact, "Alice lives in Berlin");

    // 2024-10-01 -> Tokyo
    let mut q_oct = SearchQuery::new("ooo3", "Alice lives");
    q_oct.as_of = Some(dt(2024, 10, 1));
    let oct = engine.search(q_oct).await.unwrap();
    assert_eq!(oct.len(), 1);
    assert_eq!(oct[0].edge.fact, "Alice lives in Tokyo");
}

#[tokio::test]
async fn explicit_invalidation_and_group_isolation() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(DeterministicLlm);
    let engine = TemporalEngine::new(driver.clone(), llm);

    engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "g1".to_string(),
            name: "ep-g1".to_string(),
            source: EpisodeSource::Json,
            source_description: "api".to_string(),
            content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
            reference_time: dt(2024, 1, 1),
        })
        .await
        .unwrap();

    // Group g2 should not see g1's facts.
    let g2_results = engine
        .search(SearchQuery::new("g2", "Alice Acme"))
        .await
        .unwrap();
    assert!(g2_results.is_empty());

    let g1_results = engine
        .search(SearchQuery::new("g1", "Alice Acme"))
        .await
        .unwrap();
    assert_eq!(g1_results.len(), 1);
    let edge_uuid = g1_results[0].edge.uuid;

    // Explicitly invalidate the edge at 2024-04-01 without hard-deleting it.
    engine
        .invalidate_edge(None, "g1", edge_uuid, dt(2024, 4, 1))
        .await
        .unwrap();

    assert_eq!(driver.total_entity_edges("g1"), 1);

    // Current query returns empty.
    let after_inv = engine
        .search(SearchQuery::new("g1", "Alice Acme"))
        .await
        .unwrap();
    assert!(after_inv.is_empty());

    // Point-in-time query before 2024-04-01 still sees it.
    let mut q_before = SearchQuery::new("g1", "Alice Acme");
    q_before.as_of = Some(dt(2024, 2, 1));
    let before_inv = engine.search(q_before).await.unwrap();
    assert_eq!(before_inv.len(), 1);
}

#[test]
fn schemars_generates_schemas_for_all_core_types() {
    let _ = schema_for!(EpisodicNode);
    let _ = schema_for!(EntityNode);
    let _ = schema_for!(EpisodicEdge);
    let _ = schema_for!(EntityEdge);
    let _ = schema_for!(SearchQuery);
    let _ = schema_for!(ScoredFact);
    let _ = schema_for!(Subgraph);
}

#[tokio::test]
async fn ontology_provenance_updates_deletes_search_presets_and_communities() {
    use temporalgraph_core::{EdgeTypeSpec, EngineConfig, EntityTypeSpec, OntologySchema};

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
                description: "Employed person".to_string(),
                required_attributes: vec![],
            },
        ],
        edge_types: vec![
            EdgeTypeSpec {
                name: "RELATES_TO".to_string(),
                parent_type: None,
                description: "Generic relation".to_string(),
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
    let ron_str = ron::to_string(&ontology).unwrap();
    let parsed_ontology: OntologySchema = ron::from_str(&ron_str).unwrap();
    assert_eq!(parsed_ontology, ontology);

    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(RelationScopedContradictionLlm {
        driver: driver.clone(),
    });
    let engine = TemporalEngine::with_config(
        driver.clone(),
        llm,
        EngineConfig {
            max_concurrent_extractions: 2,
            max_concurrent_embeddings: 2,
            community_max_sweeps: 5,
        },
        Some(ontology),
    );

    let ing = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("t1".to_string()),
            group_id: "g-core".to_string(),
            name: "org-chart".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice | MANAGES | Bob | Alice manages Bob".to_string(),
            reference_time: dt(2024, 1, 10),
        })
        .await
        .unwrap();

    // Provenance links episode -> edges
    let (ep, prov_edges) = engine
        .get_episode_provenance("g-core", ing.episode_uuid)
        .await
        .unwrap();
    assert!(ep.is_some());
    assert_eq!(prov_edges.len(), 1);
    let edge_uuid = prov_edges[0].uuid;

    // Update entity + regenerate embedding + label hierarchy matching
    let alice = driver
        .find_entity_by_name("g-core", "Alice")
        .await
        .unwrap()
        .unwrap();
    let updated_alice = engine
        .update_entity(
            "g-core",
            alice.uuid,
            Some("Alice Smith".to_string()),
            Some(vec!["Employee".to_string()]),
            Some("Engineering manager".to_string()),
            Some(serde_json::json!({"nested": {"level": 5}})),
        )
        .await
        .unwrap();
    assert_eq!(updated_alice.name, "Alice Smith");
    assert!(updated_alice.name_embedding.is_some());

    // Parent-type ontology search: searching "Person" matches "Employee"
    let node_hits = engine
        .search_nodes("g-core", "Alice", &["Person".to_string()], 10)
        .await
        .unwrap();
    assert_eq!(node_hits.len(), 1);
    assert_eq!(node_hits[0].entity.uuid, alice.uuid);

    // Parent-type edge search: searching "RELATES_TO" matches "MANAGES"
    let mut edge_q = SearchQuery::new("g-core", "manages");
    edge_q.edge_names = vec!["RELATES_TO".to_string()];
    let edge_hits = engine.search_edges(edge_q).await.unwrap();
    assert_eq!(edge_hits.len(), 1);

    // Episode search
    let ep_hits = engine
        .search_episodes("g-core", "org-chart", 10)
        .await
        .unwrap();
    assert_eq!(ep_hits.len(), 1);

    // Update episode & edge
    let updated_ep = engine
        .update_episode(
            "g-core",
            ing.episode_uuid,
            Some("org-chart-v2".to_string()),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(updated_ep.name, "org-chart-v2");

    let updated_edge = engine
        .update_entity_edge(
            "g-core",
            edge_uuid,
            None,
            Some("Alice Smith manages Bob".to_string()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(updated_edge.fact, "Alice Smith manages Bob");
    assert!(updated_edge.fact_embedding.is_some());

    // Explicit build_communities
    let comm_res = engine
        .build_communities(&["g-core".to_string()])
        .await
        .unwrap();
    assert!(comm_res.communities_created >= 1);
    assert!(comm_res.converged);
    let comms = engine.list_communities("g-core", 10).await.unwrap();
    assert!(!comms.is_empty());

    // Delete operations
    assert_eq!(
        engine
            .delete_entity_edges_by_type("g-core", "MANAGES")
            .await
            .unwrap(),
        1
    );
    assert!(
        engine
            .delete_episode("g-core", ing.episode_uuid)
            .await
            .unwrap()
    );
    engine.delete_group("g-core").await.unwrap();
    assert!(driver.list_entities("g-core", 10).await.unwrap().is_empty());
}

#[tokio::test]
async fn default_ontology_pack_batch_ingest_and_normalized_dedup() {
    use temporalgraph_core::OntologySchema;

    let pack = OntologySchema::default_pack().expect("default_pack loads");
    let names: Vec<&str> = pack.entity_types.iter().map(|e| e.name.as_str()).collect();
    for expected in [
        "Preference",
        "Requirement",
        "Procedure",
        "Location",
        "Event",
        "Organization",
        "Document",
        "Topic",
        "Object",
    ] {
        assert!(names.contains(&expected), "missing default type {expected}");
    }

    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(RelationScopedContradictionLlm {
        driver: driver.clone(),
    });
    let engine = TemporalEngine::with_config(driver.clone(), llm, Default::default(), Some(pack));

    let ep_id = Uuid::new_v4();
    let batch = vec![
        EpisodeInput {
            uuid: Some(ep_id),
            tenant_id: None,
            group_id: "g-batch".to_string(),
            name: "b1".to_string(),
            source: EpisodeSource::Message,
            source_description: "chat".to_string(),
            content: "Alice Smith | WORKS_AT | Acme | Alice Smith works at Acme".to_string(),
            reference_time: dt(2024, 1, 1),
        },
        EpisodeInput {
            uuid: Some(ep_id),
            tenant_id: None,
            group_id: "g-batch".to_string(),
            name: "b1-replay".to_string(),
            source: EpisodeSource::Message,
            source_description: "chat".to_string(),
            content: "Alice Smith | WORKS_AT | Acme | Alice Smith works at Acme".to_string(),
            reference_time: dt(2024, 1, 1),
        },
        EpisodeInput {
            uuid: None,
            tenant_id: None,
            group_id: "g-batch".to_string(),
            name: "b2".to_string(),
            source: EpisodeSource::Text,
            source_description: "doc".to_string(),
            // Normalized exact-match dedup: "  alice   smith " resolves to "Alice Smith"
            content: "  alice   smith  | LIVES_IN | Austin | Alice Smith lives in Austin"
                .to_string(),
            reference_time: dt(2024, 1, 2),
        },
    ];

    let results = engine.ingest_episodes_batch(batch).await.unwrap();
    assert_eq!(results.len(), 3);
    assert!(!results[0].deduplicated);
    assert!(results[1].deduplicated);
    assert!(!results[2].deduplicated);

    // Only 3 entities ("Alice Smith", "Acme", "Austin") — no duplicate for "  alice   smith "
    let entities = driver.list_entities("g-batch", 20).await.unwrap();
    assert_eq!(entities.len(), 3);
}

#[tokio::test]
async fn add_triplet_and_clear_data_isolates_groups() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(RelationScopedContradictionLlm {
        driver: driver.clone(),
    });
    let engine = TemporalEngine::new(driver.clone(), llm);

    let g_a = format!("trip-a-{}", Uuid::new_v4());
    let g_b = format!("trip-b-{}", Uuid::new_v4());

    let e_a = engine
        .add_triplet(
            &g_a,
            "Alice",
            "Acme",
            "WORKS_AT",
            "Alice works at Acme",
            Some(dt(2024, 1, 1)),
        )
        .await
        .unwrap();
    let e_b = engine
        .add_triplet(
            &g_b,
            "Bob",
            "Globex",
            "WORKS_AT",
            "Bob works at Globex",
            Some(dt(2024, 1, 2)),
        )
        .await
        .unwrap();

    assert_eq!(e_a.group_id, g_a);
    assert_eq!(e_b.group_id, g_b);

    engine.clear_data(std::slice::from_ref(&g_a)).await.unwrap();
    assert!(driver.list_entities(&g_a, 10).await.unwrap().is_empty());
    assert!(
        driver
            .get_entity_edge(&g_a, e_a.uuid)
            .await
            .unwrap()
            .is_none()
    );

    // group_b remains completely intact
    assert_eq!(driver.list_entities(&g_b, 10).await.unwrap().len(), 2);
    assert!(
        driver
            .get_entity_edge(&g_b, e_b.uuid)
            .await
            .unwrap()
            .is_some()
    );
}
