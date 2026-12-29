//! Runnable broker-free example matching `docs/eventing.md`.
//!
//! Run with:
//!   cargo run -p temporalgraph-server --no-default-features --features events-nats --example eventing_bridge

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::json;
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge,
    ExtractedEntity, ExtractionResult, GraphDriver, InMemoryGraphDriver, LlmClient, TemporalEngine,
};
use temporalgraph_events::{
    EventBridge, EventBridgeConfig, EventError, GROUP_ID_HEADER, InboundDelivery,
    InboundEpisodeMessage, OutboundEvent, OutboundPublisherAdapter, TRACEPARENT_HEADER,
};
use uuid::Uuid;

struct ExampleLlm(Arc<InMemoryGraphDriver>);

#[async_trait]
impl LlmClient for ExampleLlm {
    async fn extract_episode(
        &self,
        ep: &EpisodicNode,
        _: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        let target = if ep.content.contains("Globex") {
            "Globex"
        } else {
            "Acme"
        };
        Ok(ExtractionResult {
            entities: vec![
                ExtractedEntity {
                    name: "Alice".to_string(),
                    labels: vec!["Person".to_string()],
                    summary: "Engineer".to_string(),
                    attributes: json!({}),
                },
                ExtractedEntity {
                    name: target.to_string(),
                    labels: vec!["Org".to_string()],
                    summary: target.to_string(),
                    attributes: json!({}),
                },
            ],
            edges: vec![ExtractedEdge {
                source_name: "Alice".to_string(),
                target_name: target.to_string(),
                relation_name: "WORKS_AT".to_string(),
                fact: format!("Alice works at {target}"),
                valid_at: None,
                invalid_at: None,
                attributes: json!({}),
            }],
        })
    }

    async fn detect_contradictions(
        &self,
        new_edge: &ExtractedEdge,
        _: DateTime<Utc>,
        _: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        let mut contradicted = Vec::new();
        for g in ["acme-events"] {
            if let Some(src) = self.0.find_entity_by_name(g, &new_edge.source_name).await? {
                for edge in self.0.get_entity_edges(g, src.uuid).await? {
                    if edge.name == new_edge.relation_name && edge.fact != new_edge.fact {
                        contradicted.push(edge.uuid);
                    }
                }
            }
        }
        Ok(ContradictionDecision {
            contradicted_edge_uuids: contradicted,
            reason: Some("superseded".to_string()),
        })
    }

    async fn embed(&self, _: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(None)
    }
}

struct MemoryDelivery {
    msg: InboundEpisodeMessage,
    acked: Arc<Mutex<bool>>,
}

#[async_trait]
impl InboundDelivery for MemoryDelivery {
    fn message(&self) -> &InboundEpisodeMessage {
        &self.msg
    }
    async fn ack(&mut self) -> Result<(), EventError> {
        *self.acked.lock().unwrap() = true;
        Ok(())
    }
    async fn nack(&mut self, _: &str) -> Result<(), EventError> {
        Ok(())
    }
}

type CapturedEvent = (String, String, HashMap<String, String>, OutboundEvent);

#[derive(Default)]
struct MemoryPublisher {
    events: Mutex<Vec<CapturedEvent>>,
}

#[async_trait]
impl OutboundPublisherAdapter for MemoryPublisher {
    async fn publish(
        &self,
        key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError> {
        let ev: OutboundEvent = serde_json::from_slice(payload)?;
        self.events.lock().unwrap().push((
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
    let driver = Arc::new(InMemoryGraphDriver::new());
    let engine = Arc::new(TemporalEngine::new(
        driver.clone(),
        Arc::new(ExampleLlm(driver)),
    ));
    let publisher = Arc::new(MemoryPublisher::default());
    let bridge = EventBridge::new(engine, publisher.clone(), EventBridgeConfig::default());

    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let acked1 = Arc::new(Mutex::new(false));
    let res1 = bridge
        .process_delivery(Box::new(MemoryDelivery {
            acked: acked1.clone(),
            msg: InboundEpisodeMessage {
                subject_or_topic: "temporalgraph.episodes.acme-events".to_string(),
                headers: HashMap::from([(TRACEPARENT_HEADER.to_string(), traceparent.to_string())]),
                payload: serde_json::to_vec(&json!({
                    "uuid": Uuid::new_v4(),
                    "name": "ep-1",
                    "source": "message",
                    "content": "Alice works at Acme.",
                    "reference_time": "2024-01-15T00:00:00Z"
                }))?,
            },
        }))
        .await?;
    assert!(*acked1.lock().unwrap());
    assert_eq!(res1.edges_created, 1);

    // Second contradicting delivery emits both episode.ingested and edge.invalidated
    let acked2 = Arc::new(Mutex::new(false));
    let res2 = bridge
        .process_delivery(Box::new(MemoryDelivery {
            acked: acked2.clone(),
            msg: InboundEpisodeMessage {
                subject_or_topic: "temporalgraph.episodes.acme-events".to_string(),
                headers: HashMap::from([(TRACEPARENT_HEADER.to_string(), traceparent.to_string())]),
                payload: serde_json::to_vec(&json!({
                    "name": "ep-2",
                    "source": "message",
                    "content": "Alice works at Globex.",
                    "reference_time": "2024-06-01T00:00:00Z"
                }))?,
            },
        }))
        .await?;
    assert!(*acked2.lock().unwrap());
    assert_eq!(res2.edges_invalidated, 1);

    let published = publisher.events.lock().unwrap();
    assert_eq!(published.len(), 3);
    assert_eq!(published[0].1, "temporalgraph.episode.ingested");
    assert_eq!(published[1].1, "temporalgraph.episode.ingested");
    assert_eq!(published[2].1, "temporalgraph.edge.invalidated");
    for (key, _, headers, ev) in published.iter() {
        assert_eq!(key, "acme-events");
        assert_eq!(
            headers.get(GROUP_ID_HEADER).map(String::as_str),
            Some("acme-events")
        );
        assert_eq!(
            headers.get(TRACEPARENT_HEADER).map(String::as_str),
            Some(traceparent)
        );
        assert_eq!(ev.traceparent.as_deref(), Some(traceparent));
    }

    println!("eventing_bridge: PASS");
    Ok(())
}
