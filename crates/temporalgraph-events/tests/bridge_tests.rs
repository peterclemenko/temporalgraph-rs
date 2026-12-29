use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::json;
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge,
    ExtractedEntity, ExtractionResult, InMemoryGraphDriver, LlmClient, TemporalEngine,
};
use temporalgraph_events::{
    EventBridge, EventBridgeConfig, EventError, EventKind, InboundConsumerAdapter, InboundDelivery,
    InboundEpisodeMessage, OutboundEvent, OutboundPublisherAdapter, TRACEPARENT_HEADER,
};
use tokio::sync::{Mutex, Notify, watch};
use uuid::Uuid;

struct TestLlm {
    gate: Option<Arc<Notify>>,
    in_flight: Arc<AtomicUsize>,
    max_observed: Arc<AtomicUsize>,
}

impl TestLlm {
    fn simple() -> Self {
        Self {
            gate: None,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_observed: Arc::new(AtomicUsize::new(0)),
        }
    }
}

#[async_trait]
impl LlmClient for TestLlm {
    async fn extract_episode(
        &self,
        _episode: &EpisodicNode,
        _existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_observed.fetch_max(cur, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.notified().await;
        }
        self.in_flight.fetch_sub(1, Ordering::SeqCst);

        Ok(ExtractionResult {
            entities: vec![ExtractedEntity {
                name: "Alice".to_string(),
                labels: vec!["Person".to_string()],
                summary: "Engineer".to_string(),
                attributes: json!({}),
            }],
            edges: Vec::new(),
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

type PublishedEvent = (String, String, HashMap<String, String>, OutboundEvent);

#[derive(Default)]
struct MockPublisher {
    published: Mutex<Vec<PublishedEvent>>,
}

#[async_trait]
impl OutboundPublisherAdapter for MockPublisher {
    async fn publish(
        &self,
        key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError> {
        let event: OutboundEvent = serde_json::from_slice(payload)?;
        self.published.lock().await.push((
            key.to_string(),
            subject_or_topic.to_string(),
            headers.clone(),
            event,
        ));
        Ok(())
    }

    async fn reconnect(&self) -> Result<(), EventError> {
        Ok(())
    }
}

struct MockDelivery {
    msg: InboundEpisodeMessage,
    acked: Arc<AtomicBool>,
    nacked: Arc<AtomicBool>,
}

#[async_trait]
impl InboundDelivery for MockDelivery {
    fn message(&self) -> &InboundEpisodeMessage {
        &self.msg
    }

    async fn ack(&mut self) -> Result<(), EventError> {
        self.acked.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn nack(&mut self, _reason: &str) -> Result<(), EventError> {
        self.nacked.store(true, Ordering::SeqCst);
        Ok(())
    }
}

struct MockConsumer {
    steps: VecDeque<Result<Option<Box<dyn InboundDelivery>>, EventError>>,
    reconnects: usize,
}

#[async_trait]
impl InboundConsumerAdapter for MockConsumer {
    async fn next_delivery(&mut self) -> Result<Option<Box<dyn InboundDelivery>>, EventError> {
        self.steps.pop_front().unwrap_or(Ok(None))
    }

    async fn reconnect(&mut self) -> Result<(), EventError> {
        self.reconnects += 1;
        Ok(())
    }
}

#[tokio::test]
async fn ack_after_commit_and_traceparent_propagation() {
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        Arc::new(TestLlm::simple()),
    ));
    let publisher = Arc::new(MockPublisher::default());
    let bridge = EventBridge::new(engine, publisher.clone(), EventBridgeConfig::default());

    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let idem_uuid = Uuid::new_v4();
    let acked = Arc::new(AtomicBool::new(false));
    let nacked = Arc::new(AtomicBool::new(false));

    let delivery: Box<dyn InboundDelivery> = Box::new(MockDelivery {
        msg: InboundEpisodeMessage {
            subject_or_topic: "temporalgraph.episodes.g1".to_string(),
            headers: HashMap::from([
                (TRACEPARENT_HEADER.to_string(), traceparent.to_string()),
                ("idempotency-key".to_string(), idem_uuid.to_string()),
            ]),
            payload: serde_json::to_vec(&json!({
                "name": "ep1",
                "content": "Alice joined Acme"
            }))
            .unwrap(),
        },
        acked: acked.clone(),
        nacked: nacked.clone(),
    });

    let res = bridge.process_delivery(delivery).await.unwrap();
    assert_eq!(res.episode_uuid, idem_uuid);
    assert_eq!(res.group_id, "g1");
    assert!(acked.load(Ordering::SeqCst));
    assert!(!nacked.load(Ordering::SeqCst));

    // Invalid message -> nacked, not acked.
    let bad_acked = Arc::new(AtomicBool::new(false));
    let bad_nacked = Arc::new(AtomicBool::new(false));
    let bad_delivery = Box::new(MockDelivery {
        msg: InboundEpisodeMessage {
            subject_or_topic: "unknown.topic".to_string(),
            headers: HashMap::new(),
            payload: serde_json::to_vec(&json!({
                "name": "ep2",
                "content": "missing group_id"
            }))
            .unwrap(),
        },
        acked: bad_acked.clone(),
        nacked: bad_nacked.clone(),
    });
    assert!(bridge.process_delivery(bad_delivery).await.is_err());
    assert!(!bad_acked.load(Ordering::SeqCst));
    assert!(bad_nacked.load(Ordering::SeqCst));

    // Emit remaining event kinds and verify traceparent + group_id key.
    bridge
        .emit_event(
            EventKind::EntityUpserted,
            "g1",
            json!({ "name": "Alice" }),
            Some(traceparent.to_string()),
        )
        .await
        .unwrap();
    bridge
        .emit_event(
            EventKind::FactExpired,
            "g1",
            json!({ "edge_uuid": Uuid::new_v4() }),
            Some(traceparent.to_string()),
        )
        .await
        .unwrap();

    let published = publisher.published.lock().await;
    assert_eq!(published.len(), 3);
    assert_eq!(published[0].0, "g1");
    assert_eq!(published[0].1, "temporalgraph.episode.ingested");
    assert_eq!(
        published[0].2.get(TRACEPARENT_HEADER).map(String::as_str),
        Some(traceparent)
    );
    assert_eq!(published[1].3.kind, EventKind::EntityUpserted);
    assert_eq!(published[2].3.kind, EventKind::FactExpired);
}

#[tokio::test]
async fn consumer_reconnects_on_transient_connection_errors() {
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        Arc::new(TestLlm::simple()),
    ));
    let publisher = Arc::new(MockPublisher::default());
    let bridge = EventBridge::new(
        engine,
        publisher,
        EventBridgeConfig {
            max_reconnect_attempts: 2,
            reconnect_backoff_ms: 5,
            ..Default::default()
        },
    );

    let acked = Arc::new(AtomicBool::new(false));
    let delivery: Box<dyn InboundDelivery> = Box::new(MockDelivery {
        msg: InboundEpisodeMessage {
            subject_or_topic: "temporalgraph.episodes.g1".to_string(),
            headers: HashMap::new(),
            payload: serde_json::to_vec(&json!({
                "name": "ep-after-reconnect",
                "content": "hello"
            }))
            .unwrap(),
        },
        acked: acked.clone(),
        nacked: Arc::new(AtomicBool::new(false)),
    });

    let mut consumer = MockConsumer {
        steps: VecDeque::from(vec![
            Err(EventError::Connection("dropped 1".to_string())),
            Err(EventError::Connection("dropped 2".to_string())),
            Ok(Some(delivery)),
            Ok(None),
        ]),
        reconnects: 0,
    };

    let (_tx, rx) = watch::channel(false);
    let count = bridge.run_consumer_loop(&mut consumer, rx).await.unwrap();
    assert_eq!(count, 1);
    assert_eq!(consumer.reconnects, 2);
    assert!(acked.load(Ordering::SeqCst));
}

#[tokio::test]
async fn backpressure_limits_concurrent_in_flight_deliveries() {
    let gate = Arc::new(Notify::new());
    let llm = Arc::new(TestLlm {
        gate: Some(gate.clone()),
        in_flight: Arc::new(AtomicUsize::new(0)),
        max_observed: Arc::new(AtomicUsize::new(0)),
    });
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        llm.clone(),
    ));
    let publisher = Arc::new(MockPublisher::default());
    let bridge = Arc::new(EventBridge::new(
        engine,
        publisher,
        EventBridgeConfig {
            max_in_flight: 2,
            ..Default::default()
        },
    ));

    let mut handles = Vec::new();
    for i in 0..3 {
        let b = bridge.clone();
        handles.push(tokio::spawn(async move {
            let delivery: Box<dyn InboundDelivery> = Box::new(MockDelivery {
                msg: InboundEpisodeMessage {
                    subject_or_topic: format!("temporalgraph.episodes.g{i}"),
                    headers: HashMap::new(),
                    payload: serde_json::to_vec(&json!({
                        "name": format!("ep{i}"),
                        "content": "hello"
                    }))
                    .unwrap(),
                },
                acked: Arc::new(AtomicBool::new(false)),
                nacked: Arc::new(AtomicBool::new(false)),
            });
            b.process_delivery(delivery).await.unwrap();
        }));
    }

    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert_eq!(bridge.available_permits(), 0);
    assert!(llm.max_observed.load(Ordering::SeqCst) <= 2);

    for _ in 0..3 {
        gate.notify_one();
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(bridge.available_permits(), 2);
}

#[tokio::test]
async fn emits_core10_event_kinds_with_traceparent() {
    let engine = Arc::new(TemporalEngine::new(
        Arc::new(InMemoryGraphDriver::new()),
        Arc::new(TestLlm {
            gate: None,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_observed: Arc::new(AtomicUsize::new(0)),
        }),
    ));
    let publisher = Arc::new(MockPublisher::default());
    let bridge = EventBridge::new(engine, publisher.clone(), EventBridgeConfig::default());
    let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    for (kind, expected_topic) in [
        (EventKind::EpisodeDeleted, "temporalgraph.episode.deleted"),
        (EventKind::EntityUpdated, "temporalgraph.entity.updated"),
        (EventKind::EdgeUpdated, "temporalgraph.edge.updated"),
        (EventKind::CommunityBuilt, "temporalgraph.community.built"),
    ] {
        bridge
            .emit_event(kind, "g-c10", json!({"ok": true}), Some(tp.to_string()))
            .await
            .unwrap();
        let published = publisher.published.lock().await;
        let last = published.last().unwrap();
        assert_eq!(last.1, expected_topic);
        assert_eq!(last.2.get(TRACEPARENT_HEADER).map(String::as_str), Some(tp));
    }
}
