use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use chrono::Utc;
use temporalgraph_core::{
    ContradictionDecision, EntityEdge, EpisodeInput, EpisodeSource, ExtractedEdge, ExtractedEntity,
    ExtractionResult, InMemoryGraphDriver, LlmClient, SearchQuery, TemporalEngine,
};
use temporalgraph_events::{
    EventBridge, EventBridgeConfig, EventError, EventKind, OutboundPublisherAdapter,
};
use temporalgraph_mcp::{MemoryAddEpisodeParams, Parameters, TemporalGraphMcp};
use tower::ServiceExt;
use tracing::Instrument;
use uuid::Uuid;

struct MockLlm;

#[async_trait]
impl LlmClient for MockLlm {
    async fn extract_episode(
        &self,
        _episode: &temporalgraph_core::EpisodicNode,
        _existing_entities: &[temporalgraph_core::EntityNode],
    ) -> Result<ExtractionResult, temporalgraph_core::CoreError> {
        Ok(ExtractionResult {
            entities: vec![
                ExtractedEntity {
                    name: "Alice".to_string(),
                    labels: vec!["Person".to_string()],
                    summary: "Engineer".to_string(),
                    attributes: serde_json::json!({}),
                },
                ExtractedEntity {
                    name: "Rust".to_string(),
                    labels: vec!["Language".to_string()],
                    summary: "Systems language".to_string(),
                    attributes: serde_json::json!({}),
                },
            ],
            edges: vec![ExtractedEdge {
                source_name: "Alice".to_string(),
                target_name: "Rust".to_string(),
                relation_name: "USES".to_string(),
                fact: "Alice uses Rust".to_string(),
                attributes: serde_json::json!({}),
                valid_at: None,
                invalid_at: None,
            }],
        })
    }

    async fn detect_contradictions(
        &self,
        _new_edge: &ExtractedEdge,
        _new_valid_at: chrono::DateTime<Utc>,
        _existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, temporalgraph_core::CoreError> {
        Ok(ContradictionDecision::default())
    }

    async fn embed(&self, _text: &str) -> Result<Option<Vec<f32>>, temporalgraph_core::CoreError> {
        Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
    }
}

#[derive(Default)]
struct InMemoryPublisher {
    published: Mutex<Vec<(String, String)>>,
}

#[async_trait]
impl OutboundPublisherAdapter for InMemoryPublisher {
    async fn publish(
        &self,
        group_id: &str,
        subject: &str,
        _headers: &HashMap<String, String>,
        _payload: &[u8],
    ) -> Result<(), EventError> {
        self.published
            .lock()
            .expect("lock")
            .push((group_id.to_string(), subject.to_string()));
        Ok(())
    }

    async fn reconnect(&self) -> Result<(), EventError> {
        Ok(())
    }
}

#[test]
fn otel_logs_correlate_with_spans_across_engine_http_events_and_mcp() {
    let (subscriber, span_exporter, log_exporter, mut guard) =
        temporalgraph_core::telemetry::build_in_memory_subscriber("temporalgraph-otel-test", false);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let group_id = "otel-corr-grp";

    tracing::subscriber::with_default(subscriber, || {
        rt.block_on(async {
            let driver = Arc::new(InMemoryGraphDriver::new());
            let llm = Arc::new(MockLlm);
            let engine = Arc::new(TemporalEngine::new(driver, llm));

            // 1. TemporalEngine ingest + search inside root span
            let engine_span = tracing::info_span!("test.engine", group_id = group_id);
            async {
                engine
                    .ingest_episode(EpisodeInput {
                        uuid: Some(Uuid::new_v4()),
                        tenant_id: None,
                        group_id: group_id.to_string(),
                        name: "ep1".to_string(),
                        source: EpisodeSource::Text,
                        source_description: "test".to_string(),
                        content: "Alice uses Rust".to_string(),
                        reference_time: Utc::now(),
                    })
                    .await
                    .expect("engine ingest");
                engine
                    .search(SearchQuery::new(group_id, "Rust"))
                    .await
                    .expect("engine search");
            }
            .instrument(engine_span)
            .await;

            // 2. temporalgraph-http POST /v1/groups/{group_id}/episodes
            let http_span = tracing::info_span!("test.http", group_id = group_id);
            async {
                let app = temporalgraph_http::router(engine.clone());
                let body = serde_json::json!({
                    "name": "http-ep",
                    "content": "Alice uses Rust",
                });
                let req = Request::builder()
                    .method("POST")
                    .uri(format!("/v1/groups/{group_id}/episodes"))
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("http request");
                let resp = app.oneshot(req).await.expect("http response");
                assert_eq!(resp.status(), StatusCode::CREATED);
            }
            .instrument(http_span)
            .await;

            // 3. temporalgraph-events EventBridge::emit_event
            let events_span = tracing::info_span!("test.events", group_id = group_id);
            async {
                let publisher = Arc::new(InMemoryPublisher::default());
                let bridge =
                    EventBridge::new(engine.clone(), publisher, EventBridgeConfig::default());
                bridge
                    .emit_event(
                        EventKind::EpisodeIngested,
                        group_id,
                        serde_json::json!({"ok": true}),
                        None,
                    )
                    .await
                    .expect("emit event");
            }
            .instrument(events_span)
            .await;

            // 4. temporalgraph-mcp tool call
            let mcp_span = tracing::info_span!("test.mcp", group_id = group_id);
            async {
                let mcp = TemporalGraphMcp::new(engine.clone());
                let res = mcp
                    .memory_add_episode(Parameters(MemoryAddEpisodeParams {
                        uuid: None,
                        tenant_id: None,
                        group_id: group_id.to_string(),
                        name: "mcp-ep".to_string(),
                        source: Some("text".to_string()),
                        source_description: None,
                        content: "Alice uses Rust".to_string(),
                        reference_time: None,
                    }))
                    .await
                    .expect("mcp tool");
                assert!(!res.is_error.unwrap_or(false));
            }
            .instrument(mcp_span)
            .await;
        });
    });

    guard.force_flush();

    let spans = span_exporter.get_finished_spans().expect("finished spans");
    let logs = log_exporter.get_emitted_logs().expect("emitted logs");
    guard.shutdown();

    assert!(
        spans.len() >= 4,
        "expected >= 4 spans (engine/http/events/mcp), got {}",
        spans.len()
    );
    let trace_ids: Vec<_> = spans.iter().map(|s| s.span_context.trace_id()).collect();

    assert!(
        logs.len() >= 4,
        "expected >= 4 OTel log records across engine/http/events/mcp, got {}",
        logs.len()
    );

    let mut correlated_count = 0usize;
    let mut group_id_count = 0usize;
    for log in &logs {
        if let Some(ctx) = log.record.trace_context()
            && trace_ids.contains(&ctx.trace_id)
            && ctx.span_id.to_bytes() != [0u8; 8]
        {
            correlated_count += 1;
        }
        let has_group = log
            .record
            .attributes_iter()
            .any(|(k, v)| k.as_str() == "group_id" && format!("{v:?}").contains(group_id));
        if has_group {
            group_id_count += 1;
        }
    }

    assert!(
        correlated_count >= 4,
        "expected >= 4 OTel logs correlated to active trace_id/span_id, got {correlated_count}"
    );
    assert!(
        group_id_count >= 4,
        "expected >= 4 OTel logs carrying group_id={group_id}, got {group_id_count}"
    );
}

#[test]
fn mcp_stdio_stdout_is_pure_json_rpc_and_logs_to_stderr() {
    let bin = env!("CARGO_BIN_EXE_temporalgraph-server");
    let mut child = Command::new(bin)
        .args(["--backend", "in-memory", "mcp-stdio"])
        .env("RUST_LOG", "info")
        .env("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn temporalgraph-server mcp-stdio");

    let messages = [
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "otel-test", "version": "0.1.0" }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {
                    "group_id": "otel-stdio-grp",
                    "query": "Rust"
                }
            }
        }),
    ];

    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for msg in &messages {
            writeln!(stdin, "{msg}").expect("write json-rpc");
        }
        stdin.flush().expect("flush stdin");
    }
    drop(child.stdin.take());

    let output = child.wait_with_output().expect("wait mcp-stdio");
    assert!(
        output.status.success(),
        "mcp-stdio exited with {:?}, stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines.len() >= 3,
        "expected >= 3 JSON-RPC responses on stdout, got {}: {stdout}",
        lines.len()
    );
    for line in &lines {
        let parsed: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| {
            panic!("non-JSON-RPC output leaked to stdout: {line:?} ({e})");
        });
        assert_eq!(
            parsed["jsonrpc"], "2.0",
            "expected jsonrpc 2.0 frame: {line}"
        );
    }

    let stderr = String::from_utf8(output.stderr).expect("utf8 stderr");
    assert!(
        stderr.contains("otel-stdio-grp") || stderr.contains("executing bi-temporal search"),
        "expected structured tracing logs on stderr, got: {stderr}"
    );
}
