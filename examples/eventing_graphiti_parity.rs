//! Demonstrates the new post-commit `EventKind` envelopes and W3C `traceparent`
//! propagation documented in `docs/eventing.md`.
//!
//! Run with:
//!   cargo run -p temporalgraph-server --no-default-features --features events-nats --example eventing_graphiti_parity

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::json;
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge,
    ExtractionResult, InMemoryGraphDriver, LlmClient, TemporalEngine,
};
use temporalgraph_events::{
    EventBridge, EventBridgeConfig, EventError, EventKind, GROUP_ID_HEADER, OutboundEvent,
    OutboundPublisherAdapter, TRACEPARENT_HEADER,
};

struct NoopLlm;
#[async_trait]
impl LlmClient for NoopLlm {
    async fn extract_episode(
        &self,
        _: &EpisodicNode,
        _: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        Ok(ExtractionResult::default())
    }
    async fn detect_contradictions(
        &self,
        _: &ExtractedEdge,
        _: DateTime<Utc>,
        _: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        Ok(ContradictionDecision::default())
    }
    async fn embed(&self, _: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(None)
    }
}

type CapturedEvent = (String, String, HashMap<String, String>, OutboundEvent);

#[derive(Default)]
struct CapturePublisher {
    items: Mutex<Vec<CapturedEvent>>,
}

#[async_trait]
impl OutboundPublisherAdapter for CapturePublisher {
    async fn publish(
        &self,
        key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError> {
        let ev: OutboundEvent = serde_json::from_slice(payload)?;
        self.items.lock().unwrap().push((
            key.to_string(),
            subject_or_topic.to_string(),
            headers.clone(),
            ev,
        ));
        Ok(())
    }
    async fn reconnect(&self) -> Result<(), EventError> {
        Ok(())
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        Arc::new(NoopLlm),
    ));
    let pub_adapter = Arc::new(CapturePublisher::default());
    let bridge = EventBridge::new(engine, pub_adapter.clone(), EventBridgeConfig::default());
    let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    for (kind, topic) in [
        (EventKind::EpisodeIngested, "temporalgraph.episode.ingested"),
        (EventKind::EpisodeDeleted, "temporalgraph.episode.deleted"),
        (EventKind::EntityUpdated, "temporalgraph.entity.updated"),
        (EventKind::EdgeUpdated, "temporalgraph.edge.updated"),
        (EventKind::EdgeInvalidated, "temporalgraph.edge.invalidated"),
        (EventKind::CommunityBuilt, "temporalgraph.community.built"),
    ] {
        bridge
            .emit_event(
                kind,
                "acme-parity",
                json!({"ok": true}),
                Some(tp.to_string()),
            )
            .await?;
        let items = pub_adapter.items.lock().unwrap();
        let last = items.last().unwrap();
        assert_eq!(last.0, "acme-parity");
        assert_eq!(last.1, topic);
        assert_eq!(
            last.2.get(GROUP_ID_HEADER).map(String::as_str),
            Some("acme-parity")
        );
        assert_eq!(last.2.get(TRACEPARENT_HEADER).map(String::as_str), Some(tp));
        assert_eq!(last.3.traceparent.as_deref(), Some(tp));
    }

    println!("eventing_graphiti_parity: PASS");
    Ok(())
}
