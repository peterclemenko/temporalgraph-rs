use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use chrono::{DateTime, Utc};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use temporalgraph_core::{
    CommunityNode, ContradictionDecision, CoreError, DriverCapabilities, EntityEdge, EntityNode,
    EpisodicEdge, EpisodicNode, ExtractedEdge, ExtractedEntity, ExtractionResult, GraphDriver,
    InMemoryGraphDriver, LlmClient, Subgraph, TemporalEngine,
};
use temporalgraph_http::{ProblemDetails, router};
use tower::ServiceExt;
use uuid::Uuid;

struct MockPipeLlm {
    driver: Arc<dyn GraphDriver>,
    groups: Vec<String>,
    dims: Option<usize>,
}

impl MockPipeLlm {
    fn new(driver: Arc<dyn GraphDriver>, groups: Vec<String>, dims: Option<usize>) -> Self {
        Self {
            driver,
            groups,
            dims,
        }
    }
}

#[async_trait]
impl LlmClient for MockPipeLlm {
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
                    attributes: json!({}),
                });
                entities.push(ExtractedEntity {
                    name: dst.clone(),
                    labels: vec!["Entity".to_string()],
                    summary: dst.clone(),
                    attributes: json!({}),
                });
                edges.push(ExtractedEdge {
                    source_name: src,
                    target_name: dst,
                    relation_name: rel,
                    fact,
                    valid_at: None,
                    invalid_at: None,
                    attributes: json!({}),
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
            reason: Some("mock contradiction".to_string()),
        })
    }

    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        let Some(dims) = self.dims else {
            return Ok(None);
        };
        let lower = text.to_lowercase();
        let mut v = vec![0.0_f32; dims];
        if dims >= 1 && lower.contains("acme") {
            v[0] = 1.0;
        }
        if dims >= 2 && lower.contains("globex") {
            v[1] = 1.0;
        }
        if dims >= 3 {
            v[dims - 1] = 1.0;
        }
        Ok(Some(v))
    }
}

/// Wrapper around [`InMemoryGraphDriver`] enforcing `max_embedding_dims = Some(4)`
/// to test vector-dimension mismatch error mapping through the HTTP router.
struct DimCheckedDriver {
    inner: InMemoryGraphDriver,
    dims: usize,
}

impl DimCheckedDriver {
    fn new(dims: usize) -> Self {
        Self {
            inner: InMemoryGraphDriver::new(),
            dims,
        }
    }
}

#[async_trait]
impl GraphDriver for DimCheckedDriver {
    fn capabilities(&self) -> DriverCapabilities {
        let mut caps = self.inner.capabilities();
        caps.max_embedding_dims = Some(self.dims);
        caps
    }
    async fn health_check(&self) -> Result<(), CoreError> {
        self.inner.health_check().await
    }
    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError> {
        self.inner.save_episode(episode).await
    }
    async fn get_episode(&self, g: &str, u: Uuid) -> Result<Option<EpisodicNode>, CoreError> {
        self.inner.get_episode(g, u).await
    }
    async fn list_episodes(&self, g: &str, l: usize) -> Result<Vec<EpisodicNode>, CoreError> {
        self.inner.list_episodes(g, l).await
    }
    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError> {
        self.inner.save_entity(entity).await
    }
    async fn get_entity(&self, g: &str, u: Uuid) -> Result<Option<EntityNode>, CoreError> {
        self.inner.get_entity(g, u).await
    }
    async fn find_entity_by_name(&self, g: &str, n: &str) -> Result<Option<EntityNode>, CoreError> {
        self.inner.find_entity_by_name(g, n).await
    }
    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError> {
        self.inner.save_episodic_edge(edge).await
    }
    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError> {
        self.inner.save_entity_edge(edge).await
    }
    async fn get_entity_edge(&self, g: &str, u: Uuid) -> Result<Option<EntityEdge>, CoreError> {
        self.inner.get_entity_edge(g, u).await
    }
    async fn get_entity_edges(&self, g: &str, u: Uuid) -> Result<Vec<EntityEdge>, CoreError> {
        self.inner.get_entity_edges(g, u).await
    }
    async fn find_edges_between(
        &self,
        g: &str,
        s: Uuid,
        t: Uuid,
        n: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        self.inner.find_edges_between(g, s, t, n).await
    }
    async fn invalidate_edge(
        &self,
        g: &str,
        u: Uuid,
        inv: DateTime<Utc>,
        exp: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        self.inner.invalidate_edge(g, u, inv, exp).await
    }
    async fn search_edges_text(
        &self,
        g: &str,
        q: &str,
        l: usize,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        self.inner.search_edges_text(g, q, l).await
    }
    async fn search_edges_vector(
        &self,
        g: &str,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError> {
        if embedding.len() != self.dims {
            return Err(CoreError::Driver(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dims,
                embedding.len()
            )));
        }
        self.inner.search_edges_vector(g, embedding, limit).await
    }
    async fn get_subgraph(
        &self,
        g: &str,
        c: Uuid,
        h: usize,
        a: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError> {
        self.inner.get_subgraph(g, c, h, a).await
    }
    async fn list_entities(&self, g: &str, l: usize) -> Result<Vec<EntityNode>, CoreError> {
        self.inner.list_entities(g, l).await
    }
    async fn delete_episode(&self, g: &str, u: Uuid) -> Result<bool, CoreError> {
        self.inner.delete_episode(g, u).await
    }
    async fn delete_entity_edges_by_type(&self, g: &str, e: &str) -> Result<usize, CoreError> {
        self.inner.delete_entity_edges_by_type(g, e).await
    }
    async fn delete_group(&self, g: &str) -> Result<(), CoreError> {
        self.inner.delete_group(g).await
    }
    async fn save_community(&self, c: &CommunityNode) -> Result<(), CoreError> {
        self.inner.save_community(c).await
    }
    async fn list_communities(&self, g: &str, l: usize) -> Result<Vec<CommunityNode>, CoreError> {
        self.inner.list_communities(g, l).await
    }
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_and_capabilities_endpoints() {
    let driver = Arc::new(DimCheckedDriver::new(4));
    let llm = Arc::new(MockPipeLlm::new(driver.clone(), vec![], Some(4)));
    let engine = Arc::new(TemporalEngine::new(driver, llm));
    let app = router(engine);

    let health = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    assert_eq!(read_json(health).await["status"], "ok");

    let caps = app
        .oneshot(
            Request::builder()
                .uri("/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(caps.status(), StatusCode::OK);
    let caps_json = read_json(caps).await;
    assert_eq!(caps_json["driver_name"], "in-memory");
    assert_eq!(caps_json["supports_vector_search"], true);
    assert_eq!(caps_json["supports_fulltext_search"], true);
    assert_eq!(caps_json["supports_graph_traversal"], true);
    assert_eq!(caps_json["max_embedding_dims"], 4);
}

#[tokio::test]
async fn episodes_idempotency_sources_timeline_and_bitemporal_search() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let g1 = format!("http-g1-{}", Uuid::new_v4());
    let llm = Arc::new(MockPipeLlm::new(driver.clone(), vec![g1.clone()], Some(4)));
    let engine = Arc::new(TemporalEngine::new(driver.clone(), llm));
    let app = router(engine.clone());

    // 1. EpisodeSource::Message + Idempotency-Key replay (201 then 200)
    let idem_key = Uuid::new_v4().to_string();
    let ep1_body = json!({
        "name": "ep1",
        "source": "message",
        "content": "Alice | WORKS_AT | Acme | Alice works at Acme",
        "reference_time": "2024-01-15T00:00:00Z"
    })
    .to_string();

    let resp1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .header("Idempotency-Key", &idem_key)
                .body(Body::from(ep1_body.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::CREATED);
    assert_eq!(read_json(resp1).await["deduplicated"], false);

    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .header("Idempotency-Key", &idem_key)
                .body(Body::from(ep1_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(read_json(resp2).await["deduplicated"], true);

    // 2. EpisodeSource::Json & Text (out-of-order)
    let ep_json = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "ep-json",
                        "source": "json",
                        "content": "Alice | WORKS_AT | Globex | Alice works at Globex",
                        "reference_time": "2024-06-01T00:00:00Z"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ep_json.status(), StatusCode::CREATED);
    assert_eq!(read_json(ep_json).await["edges_invalidated"], 1);

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let tx_cutoff = Utc::now().to_rfc3339();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    // Late-arriving backfill with older valid_at (2024-01-05)
    let ep_backfill = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "ep-backfill",
                        "source": "text",
                        "content": "Carol | FOUNDED | Acme | Carol founded Acme",
                        "reference_time": "2024-01-05T00:00:00Z"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ep_backfill.status(), StatusCode::CREATED);

    // Timeline is ordered valid_at DESC
    let timeline = driver.list_episodes(&g1, 10).await.unwrap();
    assert_eq!(timeline.len(), 3);
    assert_eq!(timeline[0].name, "ep-json");
    assert_eq!(timeline[1].name, "ep1");
    assert_eq!(timeline[2].name, "ep-backfill");

    // tx_as_of before backfill excludes Carol
    let pre_tx_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/search"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "query": "Carol founded",
                        "as_of": "2024-01-10T00:00:00Z",
                        "tx_as_of": tx_cutoff
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(pre_tx_resp.status(), StatusCode::OK);
    let pre_tx_facts = read_json(pre_tx_resp).await;
    assert!(
        pre_tx_facts
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["edge"]["fact"] != "Carol founded Acme")
    );

    // Active search excludes superseded Acme; include_invalid=true surfaces it
    let active_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/search"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "query": "Alice works" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let active_facts = read_json(active_resp).await;
    assert!(
        active_facts
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["edge"]["fact"] != "Alice works at Acme")
    );

    let incl_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/search"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "query": "Alice works", "include_invalid": true }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let incl_facts = read_json(incl_resp).await;
    assert!(
        incl_facts
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["edge"]["fact"] == "Alice works at Acme")
    );
}

#[tokio::test]
async fn history_bounded_neighbors_idempotent_invalidation_and_isolation() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let g1 = format!("http-iso-a-{}", Uuid::new_v4());
    let g2 = format!("http-iso-b-{}", Uuid::new_v4());
    let llm = Arc::new(MockPipeLlm::new(
        driver.clone(),
        vec![g1.clone(), g2.clone()],
        Some(4),
    ));
    let engine = Arc::new(TemporalEngine::new(driver.clone(), llm));
    let app = router(engine);

    for (grp, content, ref_time) in [
        (
            &g1,
            "Alice | WORKS_AT | Globex | Alice works at Globex\nGlobex | LOCATED_IN | Seattle | Globex is in Seattle",
            "2024-02-01T00:00:00Z",
        ),
        (
            &g2,
            "Bob | WORKS_AT | Initech | Bob works at Initech",
            "2024-02-01T00:00:00Z",
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/groups/{grp}/episodes"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "name": "ep",
                            "source": "message",
                            "content": content,
                            "reference_time": ref_time
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
    }

    let alice = driver
        .find_entity_by_name(&g1, "Alice")
        .await
        .unwrap()
        .unwrap();
    let edge_uuid = driver.get_entity_edges(&g1, alice.uuid).await.unwrap()[0].uuid;

    // Cross-group history isolation: Alice UUID in g2 -> 404
    let cross_hist = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/groups/{g2}/entities/{}/history", alice.uuid))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cross_hist.status(), StatusCode::NOT_FOUND);

    // Bounded neighbors: max_hops = 0, 1, 2, 100
    for (hops, expected_nodes) in [(0usize, 1usize), (1, 2), (2, 3), (100, 3)] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/groups/{g1}/neighbors"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "center_node_uuid": alice.uuid,
                            "max_hops": hops
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let sg = read_json(resp).await;
        assert_eq!(sg["nodes"].as_array().unwrap().len(), expected_nodes);
    }

    // Idempotent edge invalidation (called twice)
    for _ in 0..2 {
        let inv = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/groups/{g1}/edges/{edge_uuid}/invalidate"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "invalid_at": "2024-06-01T00:00:00Z" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(inv.status(), StatusCode::OK);
        assert_eq!(read_json(inv).await["invalidated"], true);
    }

    // History with ?as_of=2024-03-01 still sees edge; ?as_of=2024-07-01 omits it
    let hist_mar = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!(
                    "/v1/groups/{g1}/entities/{}/history?as_of=2024-03-01T00:00:00Z",
                    alice.uuid
                ))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        read_json(hist_mar).await["edges"].as_array().unwrap().len(),
        1
    );

    let hist_jul = app
        .oneshot(
            Request::builder()
                .uri(format!(
                    "/v1/groups/{g1}/entities/{}/history?as_of=2024-07-01T00:00:00Z",
                    alice.uuid
                ))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        read_json(hist_jul).await["edges"].as_array().unwrap().len(),
        0
    );
}

#[tokio::test]
async fn error_mapping_and_failure_modes() {
    let driver = Arc::new(DimCheckedDriver::new(4));
    let g1 = format!("http-err-{}", Uuid::new_v4());
    let llm = Arc::new(MockPipeLlm::new(driver.clone(), vec![g1.clone()], Some(4)));
    let engine = Arc::new(TemporalEngine::new(driver, llm));
    let app = router(engine);

    // 1. Vector dimension mismatch (oversized & empty) -> 400 ProblemDetails (not 500/503)
    for bad_vec in [vec![1.0_f32; 7], vec![]] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/groups/{g1}/search"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "query": "Alice",
                            "query_embedding": bad_vec
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/problem+json"
        );
        let prob: ProblemDetails = serde_json::from_value(read_json(resp).await).unwrap();
        assert_eq!(prob.status, 400);
    }

    // 2. Malformed JSON -> 4xx
    let malformed = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{not valid json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(malformed.status().is_client_error());

    // 3. Blank group_id (%20%20) -> 400 ProblemDetails
    let blank_group = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/groups/%20%20/search")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "query": "test" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(blank_group.status(), StatusCode::BAD_REQUEST);

    // 4. Invalid UUID path param -> 400
    let bad_uuid = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/groups/{g1}/entities/not-a-uuid/history"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_uuid.status(), StatusCode::BAD_REQUEST);

    // 5. Mismatched Idempotency-Key header vs body uuid -> 400 ProblemDetails
    let mismatch = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .header("Idempotency-Key", Uuid::new_v4().to_string())
                .body(Body::from(
                    json!({
                        "uuid": Uuid::new_v4(),
                        "name": "ep",
                        "content": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mismatch.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn concurrent_requests_across_distinct_groups() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let groups: Vec<String> = (0..4)
        .map(|i| format!("http-conc-{i}-{}", Uuid::new_v4()))
        .collect();
    let llm = Arc::new(MockPipeLlm::new(driver.clone(), groups.clone(), Some(4)));
    let engine = Arc::new(TemporalEngine::new(driver, llm));
    let app = router(engine);

    let mut handles = Vec::new();
    for (idx, grp) in groups.iter().enumerate() {
        let router_clone = app.clone();
        let group_id = grp.clone();
        handles.push(tokio::spawn(async move {
            let create = router_clone
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(format!("/v1/groups/{group_id}/episodes"))
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "name": format!("ep-{idx}"),
                                "source": "message",
                                "content": format!("User{idx} | OWNS | Item{idx} | User{idx} owns Item{idx}"),
                                "reference_time": "2024-03-01T00:00:00Z"
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(create.status(), StatusCode::CREATED);

            let search = router_clone
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(format!("/v1/groups/{group_id}/search"))
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({ "query": format!("User{idx}") }).to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(search.status(), StatusCode::OK);
            let facts = read_json(search).await;
            assert_eq!(facts.as_array().unwrap().len(), 1);
            assert_eq!(
                facts[0]["edge"]["fact"],
                format!("User{idx} owns Item{idx}")
            );
        }));
    }

    for h in handles {
        h.await.expect("concurrent HTTP task must not panic");
    }
}

#[tokio::test]
async fn core10_update_delete_search_presets_and_communities() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let g1 = format!("http-c10-{}", Uuid::new_v4());
    let llm = Arc::new(MockPipeLlm::new(driver.clone(), vec![g1.clone()], Some(4)));
    let engine = Arc::new(TemporalEngine::new(driver.clone(), llm));
    let app = router(engine);

    let create = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "ep-c10",
                        "source": "message",
                        "content": "Alice | MANAGES | Bob | Alice manages Bob",
                        "reference_time": "2024-01-15T00:00:00Z"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create.status(), StatusCode::CREATED);
    let ep_uuid = read_json(create).await["episode_uuid"]
        .as_str()
        .unwrap()
        .to_string();

    let alice = driver
        .find_entity_by_name(&g1, "Alice")
        .await
        .unwrap()
        .unwrap();
    let edge_uuid = driver.get_entity_edges(&g1, alice.uuid).await.unwrap()[0].uuid;

    // PUT episode, entity, edge
    let put_ep = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/groups/{g1}/episodes/{ep_uuid}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "name": "ep-c10-v2" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(put_ep.status(), StatusCode::OK);
    assert_eq!(read_json(put_ep).await["name"], "ep-c10-v2");

    let put_ent = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/groups/{g1}/entities/{}", alice.uuid))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "name": "Alice Smith", "labels": ["Employee"] }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(put_ent.status(), StatusCode::OK);
    assert_eq!(read_json(put_ent).await["name"], "Alice Smith");

    let put_edge = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/groups/{g1}/edges/{edge_uuid}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "fact": "Alice Smith manages Bob" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(put_edge.status(), StatusCode::OK);

    // Search nodes & search episodes
    let s_nodes = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/search/nodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "query": "Alice", "labels": ["Employee"] }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(read_json(s_nodes).await.as_array().unwrap().len(), 1);

    let s_eps = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/search/episodes"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "query": "ep-c10-v2" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(read_json(s_eps).await.as_array().unwrap().len(), 1);

    // Build & list communities
    let b_comm = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/{g1}/communities/build"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(b_comm.status(), StatusCode::OK);

    let l_comm = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/groups/{g1}/communities"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(!read_json(l_comm).await.as_array().unwrap().is_empty());

    // Delete episode, delete edges by type, delete group
    let d_ep = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/groups/{g1}/episodes/{ep_uuid}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(read_json(d_ep).await["deleted"], true);

    let d_edges = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/groups/{g1}/edges?edge_name=MANAGES"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(read_json(d_edges).await["deleted"], 1);

    let d_grp = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/groups/{g1}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(read_json(d_grp).await["deleted"], true);
}
