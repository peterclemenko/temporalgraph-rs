use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use chrono::{DateTime, Utc};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge,
    ExtractedEntity, ExtractionResult, InMemoryGraphDriver, LlmClient, TemporalEngine,
};
use temporalgraph_http::{ProblemDetails, router};
use tower::ServiceExt;
use uuid::Uuid;

struct MockLlm;

#[async_trait]
impl LlmClient for MockLlm {
    async fn extract_episode(
        &self,
        _episode: &EpisodicNode,
        _existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        Ok(ExtractionResult {
            entities: vec![
                ExtractedEntity {
                    name: "Alice".to_string(),
                    labels: vec!["Person".to_string()],
                    summary: "Engineer".to_string(),
                    attributes: json!({}),
                },
                ExtractedEntity {
                    name: "Acme".to_string(),
                    labels: vec!["Organization".to_string()],
                    summary: "Company".to_string(),
                    attributes: json!({}),
                },
            ],
            edges: vec![ExtractedEdge {
                source_name: "Alice".to_string(),
                target_name: "Acme".to_string(),
                relation_name: "WORKS_AT".to_string(),
                fact: "Alice works at Acme".to_string(),
                valid_at: None,
                invalid_at: None,
                attributes: json!({}),
            }],
        })
    }

    async fn detect_contradictions(
        &self,
        _new_edge: &ExtractedEdge,
        _new_valid_at: DateTime<Utc>,
        _existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        Ok(ContradictionDecision::default())
    }

    async fn embed(&self, _text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(None)
    }
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_and_capabilities_endpoints() {
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        Arc::new(MockLlm),
    ));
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
    assert_eq!(read_json(caps).await["driver_name"], "in-memory");
}

#[tokio::test]
async fn episodes_idempotency_search_history_neighbors_and_invalidation() {
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        Arc::new(MockLlm),
    ));
    let app = router(engine);

    let idem_key = Uuid::new_v4().to_string();
    let ep_body = json!({
        "name": "ep1",
        "source": "text",
        "content": "Alice works at Acme",
        "reference_time": "2024-01-15T00:00:00Z"
    })
    .to_string();

    // First POST -> 201 Created
    let resp1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/groups/g1/episodes")
                .header(header::CONTENT_TYPE, "application/json")
                .header("Idempotency-Key", &idem_key)
                .body(Body::from(ep_body.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::CREATED);
    let body1 = read_json(resp1).await;
    assert_eq!(body1["deduplicated"], false);

    // Second POST with same Idempotency-Key -> 200 OK & deduplicated
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/groups/g1/episodes")
                .header(header::CONTENT_TYPE, "application/json")
                .header("Idempotency-Key", &idem_key)
                .body(Body::from(ep_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(read_json(resp2).await["deduplicated"], true);

    // Search
    let search_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/groups/g1/search")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "query": "Alice Acme",
                        "as_of": "2024-02-01T00:00:00Z"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(search_resp.status(), StatusCode::OK);
    let facts = read_json(search_resp).await;
    let facts_arr = facts.as_array().unwrap();
    assert_eq!(facts_arr.len(), 1);
    let edge_uuid = facts_arr[0]["edge"]["uuid"].as_str().unwrap().to_string();
    let alice_uuid = facts_arr[0]["edge"]["source_node_uuid"]
        .as_str()
        .unwrap()
        .to_string();

    // Entity history
    let hist_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/groups/g1/entities/{alice_uuid}/history"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(hist_resp.status(), StatusCode::OK);
    assert_eq!(
        read_json(hist_resp).await["edges"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // Neighbors
    let neigh_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/groups/g1/neighbors")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "center_node_uuid": alice_uuid,
                        "max_hops": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(neigh_resp.status(), StatusCode::OK);
    assert_eq!(
        read_json(neigh_resp).await["nodes"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // Invalidate edge
    let inv_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/groups/g1/edges/{edge_uuid}/invalidate"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "invalid_at": "2024-06-01T00:00:00Z" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(inv_resp.status(), StatusCode::OK);
    assert_eq!(read_json(inv_resp).await["invalidated"], true);

    // 404 Problem Details on missing entity
    let missing_id = Uuid::new_v4();
    let not_found = app
        .oneshot(
            Request::builder()
                .uri(format!("/v1/groups/g1/entities/{missing_id}/history"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(not_found.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        not_found.headers().get(header::CONTENT_TYPE).unwrap(),
        "application/problem+json"
    );
    let problem: ProblemDetails = serde_json::from_value(read_json(not_found).await).unwrap();
    assert_eq!(problem.status, 404);
}
