use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use serde_json::{Value, json};
use temporalgraph_core::{EpisodeSource, EpisodicNode};
use temporalgraph_llm::{
    Embedder, LlmEndpointConfig, LlmError, LlmExtractor, OpenAiCompatibleClient,
    TemporalGraphConfig,
};
use tokio::net::TcpListener;
use uuid::Uuid;

async fn spawn_mock_server(router: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    addr
}

fn test_episode() -> EpisodicNode {
    EpisodicNode {
        uuid: Uuid::new_v4(),
        group_id: "g1".to_string(),
        name: "ep1".to_string(),
        source: EpisodeSource::Text,
        source_description: "note".to_string(),
        content: "Alice joined Acme in Jan 2024.".to_string(),
        valid_at: Utc::now(),
        invalid_at: None,
        created_at: Utc::now(),
        expired_at: None,
        entity_edges: Vec::new(),
    }
}

#[test]
fn loads_workspace_ron_config() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ron_path = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("config/temporalgraph.ron");

    let cfg = TemporalGraphConfig::from_ron_file(&ron_path).unwrap();
    assert_eq!(cfg.llm.base_url, "http://localhost:11434/v1");
    assert_eq!(cfg.llm.chat_model, "qwen2.5:14b");
    assert_eq!(cfg.llm.embedding_model.as_deref(), Some("nomic-embed-text"));
    assert!(cfg.llm.use_json_schema_response_format);
}

#[tokio::test]
async fn extracts_entities_and_edges_and_captures_usage() {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|Json(req): Json<Value>| async move {
            assert_eq!(req["response_format"]["type"], "json_schema");
            assert_eq!(
                req["response_format"]["json_schema"]["name"],
                "extraction_result"
            );
            assert!(req["response_format"]["json_schema"]["schema"].is_object());

            let content = json!({
                "entities": [
                    { "name": "Alice", "labels": ["Person"], "summary": "Engineer" },
                    { "name": "Acme", "labels": ["Organization"], "summary": "Company" }
                ],
                "edges": [
                    {
                        "source_name": "Alice",
                        "target_name": "Acme",
                        "relation_name": "WORKS_AT",
                        "fact": "Alice works at Acme"
                    }
                ]
            })
            .to_string();

            Json(json!({
                "model": "qwen2.5:14b",
                "choices": [
                    { "message": { "content": content } }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 45,
                    "total_tokens": 165
                }
            }))
        }),
    );

    let addr = spawn_mock_server(router).await;
    let cfg = LlmEndpointConfig {
        base_url: format!("http://{addr}/v1"),
        ..Default::default()
    };
    let client = OpenAiCompatibleClient::new(cfg).unwrap();

    let resp = client.extract_episode(&test_episode(), &[]).await.unwrap();
    assert_eq!(resp.data.entities.len(), 2);
    assert_eq!(resp.data.edges.len(), 1);
    assert_eq!(resp.data.edges[0].relation_name, "WORKS_AT");
    assert_eq!(resp.data.edges[0].fact, "Alice works at Acme");

    let usage = resp.usage.unwrap();
    assert_eq!(usage.prompt_tokens, 120);
    assert_eq!(usage.completion_tokens, 45);
    assert_eq!(usage.total_tokens, 165);
    assert_eq!(usage.model.as_deref(), Some("qwen2.5:14b"));

    let cum = client.cumulative_usage();
    assert_eq!(cum.total_tokens, 165);
}

#[tokio::test]
async fn schema_validation_failure_returns_error() {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            // Missing required `fact` and `relation_name` on edge.
            let invalid_payload = json!({
                "entities": [],
                "edges": [{ "source_name": "Alice", "target_name": "Acme" }]
            })
            .to_string();

            Json(json!({
                "model": "local-model",
                "choices": [{ "message": { "content": invalid_payload } }]
            }))
        }),
    );

    let addr = spawn_mock_server(router).await;
    let cfg = LlmEndpointConfig {
        base_url: format!("http://{addr}/v1"),
        max_retries: 0,
        ..Default::default()
    };
    let client = OpenAiCompatibleClient::new(cfg).unwrap();

    let err = client
        .extract_episode(&test_episode(), &[])
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::SchemaValidation(_)));
}

#[tokio::test]
async fn retries_transient_503_then_succeeds_and_fails_when_exhausted() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_state = attempts.clone();

    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |State(counter): State<Arc<AtomicUsize>>| async move {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                (StatusCode::SERVICE_UNAVAILABLE, "overloaded".to_string())
            } else {
                let body = json!({
                    "choices": [{
                        "message": {
                            "content": json!({ "entities": [], "edges": [] }).to_string()
                        }
                    }]
                })
                .to_string();
                (StatusCode::OK, body)
            }
        })
        .with_state(attempts_state),
    );

    let addr = spawn_mock_server(router).await;
    let cfg = LlmEndpointConfig {
        base_url: format!("http://{addr}/v1"),
        max_retries: 2,
        initial_backoff_ms: 5,
        max_backoff_ms: 10,
        ..Default::default()
    };
    let client = OpenAiCompatibleClient::new(cfg).unwrap();
    let ok = client.extract_episode(&test_episode(), &[]).await.unwrap();
    assert!(ok.data.entities.is_empty());
    assert_eq!(attempts.load(Ordering::SeqCst), 3);

    // Now test exhaustion when server always returns 503.
    let always_503 = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::SERVICE_UNAVAILABLE, "down") }),
    );
    let addr2 = spawn_mock_server(always_503).await;
    let cfg2 = LlmEndpointConfig {
        base_url: format!("http://{addr2}/v1"),
        max_retries: 2,
        initial_backoff_ms: 5,
        max_backoff_ms: 10,
        ..Default::default()
    };
    let client2 = OpenAiCompatibleClient::new(cfg2).unwrap();
    let err = client2
        .extract_episode(&test_episode(), &[])
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        LlmError::RetriesExhausted { attempts: 3, .. }
    ));
}

#[tokio::test]
async fn embeds_batch_and_tracks_usage() {
    let router = Router::new().route(
        "/v1/embeddings",
        post(|| async {
            Json(json!({
                "model": "nomic-embed-text",
                "data": [
                    { "index": 1, "embedding": [0.3, 0.4] },
                    { "index": 0, "embedding": [0.1, 0.2] }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 0,
                    "total_tokens": 10
                }
            }))
        }),
    );

    let addr = spawn_mock_server(router).await;
    let cfg = LlmEndpointConfig {
        base_url: format!("http://{addr}/v1"),
        ..Default::default()
    };
    let client = OpenAiCompatibleClient::new(cfg).unwrap();

    let resp = client
        .embed_batch(&["first".to_string(), "second".to_string()])
        .await
        .unwrap();
    assert_eq!(resp.data, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
    assert_eq!(resp.usage.unwrap().total_tokens, 10);
}
