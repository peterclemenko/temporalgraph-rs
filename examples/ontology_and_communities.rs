//! End-to-end example for ontologies, provenance, updates/deletes,
//! `search_nodes`/`search_episodes`/`search_edges`, and `build_communities`.
//!
//! Run with:
//!   cargo run -p temporalgraph-server --no-default-features --features grafeo --example ontology_and_communities

use std::path::PathBuf;
use std::sync::Arc;

use axum::{Json, Router, routing::post};
use chrono::{TimeZone, Utc};
use serde_json::{Value, json};
use temporalgraph_core::{
    EdgeTypeSpec, EngineConfig, EntityTypeSpec, EpisodeInput, EpisodeSource, GraphDriver,
    OntologySchema, SearchQuery, TemporalEngine,
};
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
        let msgs = body["messages"].to_string();
        let content = if msgs.to_lowercase().contains("contradict") {
            json!({ "contradicted_edge_uuids": [], "reason": null }).to_string()
        } else {
            json!({
                "entities": [
                    {"name": "Alice", "labels": ["Employee"], "summary": "Manager", "attributes": {}},
                    {"name": "Bob", "labels": ["Employee"], "summary": "Engineer", "attributes": {}}
                ],
                "edges": [{
                    "source_name": "Alice",
                    "target_name": "Bob",
                    "relation_name": "MANAGES",
                    "fact": "Alice manages Bob",
                    "valid_at": null,
                    "invalid_at": null,
                    "attributes": {}
                }]
            })
            .to_string()
        };
        Json(json!({
            "id": "chatcmpl-ex",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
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

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let base_url = start_mock_openai().await?;
    let dir = std::env::temp_dir().join(format!("temporalgraph-ex-ont-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir)?;
    let _guard = TempDirGuard(dir.clone());

    let driver = Arc::new(GrafeoDriver::open(GrafeoConfig {
        data_dir: Some(dir),
        ..Default::default()
    })?);
    let llm = Arc::new(OpenAiCompatibleClient::new(LlmEndpointConfig {
        base_url,
        api_key: Some("k".to_string()),
        api_key_env: None,
        chat_model: "mock".to_string(),
        embedding_model: Some("mock-embed".to_string()),
        ..Default::default()
    })?);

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
                description: "Staff member".to_string(),
                required_attributes: vec![],
            },
        ],
        edge_types: vec![
            EdgeTypeSpec {
                name: "RELATES_TO".to_string(),
                parent_type: None,
                description: "Generic".to_string(),
                source_types: vec![],
                target_types: vec![],
            },
            EdgeTypeSpec {
                name: "MANAGES".to_string(),
                parent_type: Some("RELATES_TO".to_string()),
                description: "Manages".to_string(),
                source_types: vec!["Employee".to_string()],
                target_types: vec!["Employee".to_string()],
            },
        ],
    };

    let engine = TemporalEngine::with_config(
        driver.clone(),
        llm,
        EngineConfig {
            max_concurrent_extractions: 2,
            max_concurrent_embeddings: 4,
            community_max_sweeps: 5,
        },
        Some(ontology),
    );

    let group_id = format!("ont-ex-{}", Uuid::new_v4());
    let ing = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("t1".to_string()),
            group_id: group_id.clone(),
            name: "org-chart".to_string(),
            source: EpisodeSource::Message,
            source_description: "hr".to_string(),
            content: "Alice manages Bob.".to_string(),
            reference_time: Utc.with_ymd_and_hms(2024, 1, 15, 0, 0, 0).unwrap(),
        })
        .await?;

    // Provenance
    let (ep, edges) = engine
        .get_episode_provenance(&group_id, ing.episode_uuid)
        .await?;
    assert!(ep.is_some());
    assert_eq!(edges.len(), 1);
    let edge_uuid = edges[0].uuid;

    // Update entity + regenerate embedding + parent-type search
    let alice = driver
        .find_entity_by_name(&group_id, "Alice")
        .await?
        .expect("Alice exists");
    let updated_alice = engine
        .update_entity(
            &group_id,
            alice.uuid,
            Some("Alice Smith".to_string()),
            Some(vec!["Employee".to_string()]),
            Some("VP Engineering".to_string()),
            Some(json!({"nested": {"dept": "eng"}})),
        )
        .await?;
    assert!(updated_alice.name_embedding.is_some());

    let node_hits = engine
        .search_nodes(&group_id, "Alice", &["Person".to_string()], 10)
        .await?;
    assert_eq!(node_hits.len(), 1);

    let ep_hits = engine.search_episodes(&group_id, "org-chart", 10).await?;
    assert_eq!(ep_hits.len(), 1);

    let mut edge_q = SearchQuery::new(&group_id, "manages");
    edge_q.edge_names = vec!["RELATES_TO".to_string()];
    assert_eq!(engine.search_edges(edge_q).await?.len(), 1);

    // Update edge
    let upd_edge = engine
        .update_entity_edge(
            &group_id,
            edge_uuid,
            None,
            Some("Alice Smith manages Bob".to_string()),
            None,
        )
        .await?;
    assert!(upd_edge.fact_embedding.is_some());

    // Explicit build_communities
    let comm_res = engine
        .build_communities(std::slice::from_ref(&group_id))
        .await?;
    assert!(comm_res.communities_created >= 1);
    assert!(!engine.list_communities(&group_id, 10).await?.is_empty());

    // Scoped deletes
    assert!(engine.delete_episode(&group_id, ing.episode_uuid).await?);
    assert_eq!(
        engine
            .delete_entity_edges_by_type(&group_id, "MANAGES")
            .await?,
        1
    );
    engine.delete_group(&group_id).await?;
    assert!(driver.list_entities(&group_id, 10).await?.is_empty());

    println!("ontology_and_communities: PASS");
    Ok(())
}
