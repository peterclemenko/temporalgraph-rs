//! Runnable end-to-end example matching `docs/library.md`.
//!
//! Run with:
//!   cargo run -p temporalgraph-server --no-default-features --features grafeo --example library_quickstart

use std::path::PathBuf;
use std::sync::Arc;

use axum::{Json, Router, routing::post};
use chrono::{TimeZone, Utc};
use serde_json::{Value, json};
use temporalgraph_core::{EpisodeInput, EpisodeSource, GraphDriver, SearchQuery, TemporalEngine};
use temporalgraph_driver_grafeo::{GrafeoConfig, GrafeoDriver};
use temporalgraph_llm::{LlmEndpointConfig, OpenAiCompatibleClient};
use tokio::net::TcpListener;
use uuid::Uuid;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn start_mock_openai() -> anyhow::Result<String> {
    async fn chat(Json(body): Json<Value>) -> Json<Value> {
        let messages = body["messages"].to_string();
        let content = if messages.to_lowercase().contains("contradict") {
            let mut uuids = Vec::new();
            if messages.contains("Alice works at Acme") {
                let clean = messages.replace('\\', "");
                for token in clean.split('"') {
                    if let Ok(u) = Uuid::parse_str(token) {
                        uuids.push(u.to_string());
                    }
                }
            }
            json!({ "contradicted_edge_uuids": uuids, "reason": "superseded" }).to_string()
        } else if messages.contains("Globex") {
            json!({
                "entities": [
                    {"name": "Alice", "labels": ["Person"], "summary": "Engineer", "attributes": {}},
                    {"name": "Globex", "labels": ["Organization"], "summary": "Company", "attributes": {}}
                ],
                "edges": [{
                    "source_name": "Alice",
                    "target_name": "Globex",
                    "relation_name": "WORKS_AT",
                    "fact": "Alice works at Globex",
                    "valid_at": null,
                    "invalid_at": null,
                    "attributes": {}
                }]
            })
            .to_string()
        } else {
            json!({
                "entities": [
                    {"name": "Alice", "labels": ["Person"], "summary": "Engineer", "attributes": {}},
                    {"name": "Acme", "labels": ["Organization"], "summary": "Company", "attributes": {}}
                ],
                "edges": [{
                    "source_name": "Alice",
                    "target_name": "Acme",
                    "relation_name": "WORKS_AT",
                    "fact": "Alice works at Acme",
                    "valid_at": null,
                    "invalid_at": null,
                    "attributes": {}
                }]
            })
            .to_string()
        };
        Json(json!({
            "id": "chatcmpl-example",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        }))
    }

    async fn embeddings() -> Json<Value> {
        Json(json!({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.5, 1.0]}],
            "usage": {"prompt_tokens": 5, "total_tokens": 5}
        }))
    }

    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(embeddings));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(format!("http://{addr}/v1"))
}

#[cfg(feature = "neo4j")]
#[allow(dead_code)]
async fn _neo4j_connect_snippet() -> anyhow::Result<()> {
    use temporalgraph_driver_neo4j::{Neo4jConfig, Neo4jDriver};
    let driver = Neo4jDriver::connect(Neo4jConfig {
        uri: "bolt://127.0.0.1:7687".to_string(),
        user: "neo4j".to_string(),
        password: "password".to_string(),
        vector_dimensions: 768,
        ..Default::default()
    })
    .await?;
    driver.ensure_indexes().await?;
    Ok(())
}

#[cfg(feature = "falkordb")]
#[allow(dead_code)]
async fn _falkordb_connect_snippet() -> anyhow::Result<()> {
    use temporalgraph_driver_falkordb::{FalkorDbConfig, FalkorDbDriver};
    let driver = FalkorDbDriver::connect(FalkorDbConfig {
        url: "redis://127.0.0.1:6379".to_string(),
        graph_name: "temporalgraph".to_string(),
        vector_dimensions: 768,
    })
    .await?;
    driver.ensure_indexes().await?;
    Ok(())
}

#[cfg(feature = "dgraph")]
#[allow(dead_code)]
async fn _dgraph_connect_snippet() -> anyhow::Result<()> {
    use temporalgraph_driver_dgraph::{DgraphConfig, DgraphDriver};
    let driver = DgraphDriver::connect(DgraphConfig {
        endpoint: "http://127.0.0.1:9080".to_string(),
    })
    .await?;
    driver.ensure_schema().await?;
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let base_url = start_mock_openai().await?;
    let dir = std::env::temp_dir().join(format!("temporalgraph-ex-lib-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir)?;
    let _guard = TempDirGuard(dir.clone());

    let driver = Arc::new(GrafeoDriver::open(GrafeoConfig {
        data_dir: Some(dir),
        ..Default::default()
    })?);
    assert_eq!(driver.capabilities().driver_name, "grafeo");

    let llm = Arc::new(OpenAiCompatibleClient::new(LlmEndpointConfig {
        base_url,
        api_key: Some("example-key".to_string()),
        api_key_env: None,
        chat_model: "mock-chat".to_string(),
        embedding_model: Some("mock-embed".to_string()),
        ..Default::default()
    })?);

    let engine = TemporalEngine::new(driver.clone(), llm);
    let group_id = format!("ex-lib-{}", Uuid::new_v4());
    let ep_uuid = Uuid::new_v4();

    // 1. Ingest with explicit UUID for idempotent replay
    let ep1 = EpisodeInput {
        uuid: Some(ep_uuid),
        tenant_id: Some("tenant-1".to_string()),
        group_id: group_id.clone(),
        name: "hire-alice".to_string(),
        source: EpisodeSource::Message,
        source_description: "hr-chat".to_string(),
        content: "Alice joined Acme as Staff Engineer.".to_string(),
        reference_time: Utc.with_ymd_and_hms(2024, 1, 15, 0, 0, 0).unwrap(),
    };
    let first = engine.ingest_episode(ep1.clone()).await?;
    assert!(!first.deduplicated);
    assert_eq!(first.edges_created, 1);

    let replay = engine.ingest_episode(ep1).await?;
    assert!(replay.deduplicated);

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let tx_cutoff = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    // 2. Contradiction / superseding fact
    let ep2 = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("tenant-1".to_string()),
            group_id: group_id.clone(),
            name: "alice-moves".to_string(),
            source: EpisodeSource::Json,
            source_description: "hr-webhook".to_string(),
            content: "Alice now works at Globex.".to_string(),
            reference_time: Utc.with_ymd_and_hms(2024, 6, 1, 0, 0, 0).unwrap(),
        })
        .await?;
    assert_eq!(ep2.edges_invalidated, 1);

    // 3. Active search
    let current = engine
        .search(SearchQuery::new(&group_id, "Alice works"))
        .await?;
    assert_eq!(current[0].edge.fact, "Alice works at Globex");

    // 4. Point-in-time (as_of) & transaction-time (tx_as_of) replay
    let mut past = SearchQuery::new(&group_id, "Alice works");
    past.as_of = Some(Utc.with_ymd_and_hms(2024, 3, 1, 0, 0, 0).unwrap());
    past.tx_as_of = Some(tx_cutoff);
    let march_facts = engine.search(past).await?;
    assert_eq!(march_facts[0].edge.fact, "Alice works at Acme");

    // 5. Include invalidated history
    let mut with_history = SearchQuery::new(&group_id, "Alice works");
    with_history.include_invalid = true;
    let all_facts = engine.search(with_history).await?;
    assert_eq!(all_facts.len(), 2);

    // 6. Entity history & bounded subgraph expansion
    let alice = driver
        .find_entity_by_name(&group_id, "Alice")
        .await?
        .expect("Alice exists");
    let history = driver.get_entity_edges(&group_id, alice.uuid).await?;
    assert_eq!(history.len(), 2);
    let sg = engine.get_subgraph(&group_id, alice.uuid, 2, None).await?;
    assert!(sg.nodes.len() >= 2);

    // 7. Explicit idempotent edge invalidation
    engine
        .invalidate_edge(
            Some("tenant-1"),
            &group_id,
            current[0].edge.uuid,
            Utc.with_ymd_and_hms(2024, 9, 1, 0, 0, 0).unwrap(),
        )
        .await?;

    println!("library_quickstart: PASS");
    Ok(())
}
